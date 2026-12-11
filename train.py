#!/usr/bin/env python3
"""CPU spoken-grammar training. CSV columns default to id,audio,transcript,score.

Frozen pretrained encoders are always in eval mode. Checkpoints store the small
trainable state, not duplicate pretrained weights; inference downloads/reuses the
same pinned model revisions. See README.md for assumptions and verification.
"""
import argparse
import csv
import math
import random
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import BertModel, BertTokenizerFast, Wav2Vec2FeatureExtractor, Wav2Vec2Model
from huggingface_hub import hf_hub_download


def resolve_model_revision(name, revision):
    """Resolve an HF ref to the immutable snapshot hash, across Transformers versions."""
    if Path(name).is_dir():
        return revision
    cached = Path(hf_hub_download(name, "config.json", revision=revision, token=False))
    if cached.parent.parent.name != "snapshots":
        raise ValueError(f"Unexpected HuggingFace cache layout: {cached}")
    return cached.parent.name

SAMPLE_RATE = 16000
MIN_SAMPLES = 400  # wav2vec2-base's convolutional receptive field


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    # DataLoader gives each worker a distinct torch initial seed on every epoch.
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def augment_audio(audio):
    """Gain then noise; measured noise RMS gives the drawn SNR exactly.

    Do not clip: clipping would change both the waveform and intended SNR.
    Silence remains silence because its signal-to-noise ratio is undefined.
    """
    gain_db = np.random.uniform(-6.0, 6.0)
    audio = audio * np.float32(10 ** (gain_db / 20))
    snr_db = np.random.uniform(15.0, 30.0)
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if rms > 0:
        noise = np.random.normal(size=audio.shape).astype(np.float32)
        noise_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
        if noise_rms > 0:
            audio = audio + noise * np.float32(rms / (10 ** (snr_db / 20) * noise_rms))
    return audio.astype(np.float32, copy=False)


class GrammarDataset(Dataset):
    """Validate CSV/header metadata, but load waveform payloads only in __getitem__.

    Bad rows are reported and omitted, preserving valid rows' original order.
    A file that fails only at read time is reported and returns None. The collator
    filters it (including entirely invalid batches). No label is fabricated.
    """
    def __init__(self, csv_path, audio_root=None, training=False, max_audio_sec=10.0,
                 id_col="id", audio_col="audio", text_col="transcript", score_col="score"):
        self.csv_path = Path(csv_path).resolve()
        self.audio_root = Path(audio_root).resolve() if audio_root else self.csv_path.parent
        if not math.isfinite(max_audio_sec) or max_audio_sec * SAMPLE_RATE < MIN_SAMPLES:
            raise ValueError("max_audio_sec must allow at least 400 samples (0.025 s)")
        self.max_samples = int(max_audio_sec * SAMPLE_RATE)
        self.training = training
        self.rows = []
        self.rejected = []
        columns = [id_col, audio_col, text_col, score_col]
        with self.csv_path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not set(columns).issubset(reader.fieldnames):
                raise ValueError(f"CSV must contain columns {columns}; got {reader.fieldnames}")
            for index, row in enumerate(reader):
                try:
                    sample_id = (row[id_col] or "").strip()
                    text = (row[text_col] or "").strip()
                    name = (row[audio_col] or "").strip()
                    if not sample_id or not text or not name:
                        raise ValueError("empty id, transcript or audio path")
                    score = float(row[score_col])
                    if not math.isfinite(score) or not score.is_integer() or not 1 <= score <= 5:
                        raise ValueError("score must be an integer from 1 to 5")
                    path = self.audio_root / name
                    info = sf.info(str(path))
                    if info.format not in {"WAV", "WAVEX", "RF64"} or path.suffix.lower() != ".wav":
                        raise ValueError("expected a WAV file")
                    if info.samplerate != SAMPLE_RATE or info.channels != 1:
                        raise ValueError("expected mono 16 kHz audio (no implicit resampling)")
                    if min(info.frames, self.max_samples) < MIN_SAMPLES:
                        raise ValueError("audio too short for wav2vec2 (minimum 400 samples)")
                    self.rows.append(dict(id=sample_id, text=text, score=score,
                                          path=str(path), index=index))
                except (ValueError, TypeError, OSError, RuntimeError) as exc:
                    message = f"CSV row {index + 2}: {exc}"
                    self.rejected.append(message)
                    warnings.warn(message)
        if not self.rows:
            raise ValueError(f"No valid samples in {self.csv_path}")
        print(f"DATA {self.csv_path.name}: accepted={len(self.rows)} rejected={len(self.rejected)} "
              f"augmentation={self.training}", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        try:
            # Truncation happens at disk read, BEFORE augmentation and preprocessing.
            audio, sr = sf.read(row["path"], frames=self.max_samples, dtype="float32")
            if sr != SAMPLE_RATE or audio.ndim != 1 or len(audio) < MIN_SAMPLES:
                raise ValueError("waveform changed or has invalid shape/length")
            if not np.isfinite(audio).all():
                raise ValueError("waveform contains NaN or infinity")
            if self.training:
                audio = augment_audio(audio)
            if not np.isfinite(audio).all():
                raise ValueError("augmentation produced nonfinite audio")
            return dict(row, audio=audio)
        except (ValueError, OSError, RuntimeError) as exc:
            warnings.warn(f"Skipping id={row['id']!r} on read: {exc}")
            return None

    def audit_training_payloads(self):
        """Stream one unaugmented clip at a time before sizing the LR schedule.

        No waveform is cached. Normal sample requests still read from disk. This
        extra read prevents header-valid but corrupt/nonfinite training files from
        inflating the planned number of optimizer steps. Files must stay stable
        afterwards; late read failures are still handled by the collator.
        """
        previous_training = self.training
        self.training = False
        readable = []
        try:
            for index, row in enumerate(self.rows):
                if self[index] is not None:
                    readable.append(row)
                else:
                    self.rejected.append(f"Unreadable training payload id={row['id']!r}")
        finally:
            self.training = previous_training
        removed = len(self.rows) - len(readable)
        self.rows = readable
        if not self.rows:
            raise ValueError("No readable training samples after payload audit")
        print(f"TRAIN PAYLOAD AUDIT readable={len(self.rows)} removed={removed}; "
              "no augmentation, no waveform cache", flush=True)


class GrammarCollator:
    def __init__(self, feature_extractor, tokenizer, max_text_tokens=128):
        if not 2 <= max_text_tokens <= tokenizer.model_max_length:
            raise ValueError("max_text_tokens must be between 2 and BERT's token limit")
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        # Packed sequences and unpadded audio slicing both require valid prefixes,
        # including when a supplied local tokenizer/processor defaults to left padding.
        self.feature_extractor.padding_side = "right"
        self.tokenizer.padding_side = "right"
        self.max_text_tokens = max_text_tokens

    def __call__(self, samples):
        samples = [s for s in samples if s is not None]
        if not samples:
            return None
        audio = self.feature_extractor([s["audio"] for s in samples],
                                       sampling_rate=SAMPLE_RATE, padding=True,
                                       return_attention_mask=True, return_tensors="pt")
        text = self.tokenizer([s["text"] for s in samples], padding=True, truncation=True,
                              max_length=self.max_text_tokens, return_tensors="pt")
        return dict(audio=audio["input_values"], audio_mask=audio["attention_mask"].bool(),
                    text_ids=text["input_ids"], text_mask=text["attention_mask"].bool(),
                    scores=torch.tensor([s["score"] for s in samples], dtype=torch.float32),
                    ids=[s["id"] for s in samples], indices=[s["index"] for s in samples])


def make_loader(dataset, collator, batch_size, num_workers, seed, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collator,
                      num_workers=num_workers, worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(seed), persistent_workers=False)


def masked_mean(sequence, valid):
    return sequence.masked_fill(~valid.unsqueeze(-1), 0).sum(1) / valid.sum(1).clamp_min(1).unsqueeze(-1)


def masked_max(sequence, valid):
    return sequence.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(1).values


@dataclass
class ModelConfig:
    audio_name: str = "facebook/wav2vec2-base-960h"
    text_name: str = "bert-base-uncased"
    audio_revision: str = "main"
    text_revision: str = "main"
    d: int = 128
    dropout: float = 0.1


class GrammarModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.d < 8 or config.d % 4:
            raise ValueError("d must be >=8 and divisible by 4")
        config.audio_revision = resolve_model_revision(config.audio_name, config.audio_revision)
        config.text_revision = resolve_model_revision(config.text_name, config.text_revision)
        self.config = config
        self.audio_encoder = Wav2Vec2Model.from_pretrained(
            config.audio_name, revision=config.audio_revision, token=False)
        self.text_encoder = BertModel.from_pretrained(
            config.text_name, revision=config.text_revision, add_pooling_layer=False, token=False)
        for encoder in (self.audio_encoder, self.text_encoder):
            encoder.requires_grad_(False)
            encoder.eval()
        self.audio_layer_weights = nn.Parameter(torch.zeros(self.audio_encoder.config.num_hidden_layers + 1))
        self.text_layer_weights = nn.Parameter(torch.zeros(self.text_encoder.config.num_hidden_layers + 1))
        d = config.d
        self.audio_projection = nn.Linear(self.audio_encoder.config.hidden_size, d)
        self.text_projection = nn.Linear(self.text_encoder.config.hidden_size, d)
        self.audio_transformer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=4*d, dropout=config.dropout, batch_first=True)
        self.audio_pool = nn.Linear(d, 1)
        self.text_gru = nn.GRU(d, d//2, batch_first=True, bidirectional=True)
        self.text_pool_projection = nn.Linear(2*d, d)
        self.cross_attention = nn.MultiheadAttention(d, 4, dropout=config.dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        self.gate = nn.Linear(3*d, 3*d)
        self.head = nn.Sequential(nn.Linear(d, d//2), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(d//2, 1))

    def train(self, mode=True):
        super().train(mode)
        # Freezing gradients alone does not disable dropout/layerdrop.
        self.audio_encoder.eval()
        self.text_encoder.eval()
        return self

    @staticmethod
    def mix_layers(hidden_states, weights):
        return (torch.stack(hidden_states, dim=0) * weights.softmax(0)[:, None, None, None]).sum(0)

    def audio_sequence(self, audio, audio_mask):
        sequences = []
        for waveform, mask in zip(audio, audio_mask):
            length = int(mask.sum())
            # wav2vec2-base uses temporal GroupNorm: even an attention mask cannot
            # prevent padded waveform samples affecting its convolutional features.
            # Encode each UNPADDED clip, then pad frames for trainable layers.
            with torch.no_grad():
                states = self.audio_encoder(waveform[:length].unsqueeze(0),
                                            output_hidden_states=True).hidden_states
            # OUTSIDE no_grad: layer-mixture scalars must receive gradients.
            sequences.append(self.mix_layers(states, self.audio_layer_weights).squeeze(0))
        lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
        sequence = pad_sequence(sequences, batch_first=True)
        valid = torch.arange(sequence.size(1))[None, :] < lengths[:, None]
        sequence = self.audio_projection(sequence)
        sequence = self.audio_transformer(sequence, src_key_padding_mask=~valid)
        return sequence, valid

    def forward(self, batch, return_details=False):
        audio, audio_valid = self.audio_sequence(batch["audio"], batch["audio_mask"])
        logits = self.audio_pool(audio).squeeze(-1).masked_fill(~audio_valid, float("-inf"))
        a = (audio * logits.softmax(1).unsqueeze(-1)).sum(1)
        text_valid = batch["text_mask"]
        with torch.no_grad():
            states = self.text_encoder(input_ids=batch["text_ids"], attention_mask=text_valid,
                                       output_hidden_states=True).hidden_states
        text = self.text_projection(self.mix_layers(states, self.text_layer_weights))
        lengths = text_valid.sum(1).cpu()
        packed = pack_padded_sequence(text, lengths, batch_first=True, enforce_sorted=False)
        packed_output, _ = self.text_gru(packed)
        text, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=text.size(1))
        t = self.text_pool_projection(torch.cat([masked_mean(text, text_valid), masked_max(text, text_valid)], -1))
        attended, _ = self.cross_attention(query=text, key=audio, value=audio,
                                           key_padding_mask=~audio_valid, need_weights=False)
        cross = self.cross_norm(text + attended)
        c = masked_mean(cross, text_valid)
        sources = torch.stack([a, t, c], dim=1)
        gates = self.gate(torch.cat([a, t, c], -1)).view(-1, 3, self.config.d).softmax(dim=1)
        fused = (sources * gates).sum(dim=1)
        # Smooth bounded regression; never post-hoc clamp during training.
        prediction = 1.0 + 4.0 * torch.sigmoid(self.head(fused).squeeze(-1))
        if return_details:
            return prediction, dict(gates=gates, audio_valid=audio_valid, text_valid=text_valid,
                                    audio_vector=a, text_vector=t, cross_vector=c)
        return prediction


def build_optimizer(model, sequence_lr=1e-5, head_lr=1e-3, print_groups=True):
    """Exactly 2 LR families x 2 decay policies; every trainable tensor once."""
    norm_ids = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm)
                for p in m.parameters(recurse=False)}
    groups = {(family, decay): [] for family in ("sequence", "fast") for decay in (True, False)}
    names = {key: [] for key in groups}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        fast = name in {"audio_layer_weights", "text_layer_weights"} or name.startswith(("gate.", "head."))
        family = "fast" if fast else "sequence"
        # GRU/MHA biases use bias_ih_l0/in_proj_bias, not just a '.bias' suffix.
        decay = not ("bias" in name.rsplit(".", 1)[-1] or id(p) in norm_ids or "layer_weights" in name)
        key = (family, decay)
        groups[key].append(p)
        names[key].append(name)
    optimizer_groups = []
    for (family, decay), params in groups.items():
        optimizer_groups.append(dict(params=params, lr=sequence_lr if family == "sequence" else head_lr,
                                     weight_decay=0.01 if decay else 0.0,
                                     group_name=f"{family}/{'decay' if decay else 'no_decay'}",
                                     param_names=names[(family, decay)]))
    optimizer = torch.optim.AdamW(optimizer_groups)
    if print_groups:
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"PARAMETERS frozen={frozen:,} trainable={trainable:,}", flush=True)
        for i, group in enumerate(optimizer.param_groups):
            print(f"GROUP {i}: {group['group_name']} tensors={len(group['params'])} "
                  f"parameters={sum(p.numel() for p in group['params']):,} "
                  f"lr={group['lr']:g} weight_decay={group['weight_decay']:g}", flush=True)
    return optimizer


def make_scheduler(optimizer, total_steps, warmup_ratio=0.1):
    if total_steps < 1 or not 0 <= warmup_ratio < 1:
        raise ValueError("total_steps must be positive and warmup_ratio in [0,1)")
    warmup = min(total_steps - 1, max(1, int(total_steps * warmup_ratio))) if warmup_ratio > 0 else 0

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def regression_metrics(targets, predictions):
    y, p = np.asarray(targets, dtype=np.float64), np.asarray(predictions, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or len(y) == 0:
        raise ValueError("Metrics require equally sized nonempty 1-D arrays")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Nonfinite predictions or targets")
    rmse = float(np.sqrt(np.mean((p-y)**2)))
    yc, pc = y-y.mean(), p-p.mean()
    denominator = float(np.linalg.norm(yc) * np.linalg.norm(pc))
    pearson = float(np.clip(np.dot(yc, pc) / denominator, -1, 1)) if denominator > 0 else float("nan")
    return dict(pearson=pearson, rmse=rmse, n=len(y))


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    records = []
    for batch in loader:
        if batch is None:
            continue
        predictions = model(batch)
        if not torch.isfinite(predictions).all():
            raise FloatingPointError("Nonfinite evaluation prediction")
        for index, sample_id, score, prediction in zip(batch["indices"], batch["ids"], batch["scores"].tolist(), predictions.tolist()):
            records.append(dict(index=index, id=sample_id, true_score=score, predicted_score=prediction))
    records.sort(key=lambda r: r["index"])
    metrics = regression_metrics([r["true_score"] for r in records], [r["predicted_score"] for r in records])
    return metrics, records


def train_epoch(model, loader, optimizer, scheduler, l1_weight, mse_weight, clip_norm):
    model.train()
    totals = np.zeros(3, dtype=np.float64)
    examples, steps, norm_total = 0, 0, 0.0
    for batch in loader:
        if batch is None:
            continue
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch)
        l1 = F.l1_loss(prediction, batch["scores"])
        mse = F.mse_loss(prediction, batch["scores"])
        loss = l1_weight * l1 + mse_weight * mse
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                             clip_norm, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()  # Exactly once AFTER each optimizer update; not per epoch.
        n = len(batch["scores"])
        totals += n * np.array([loss.item(), l1.item(), mse.item()])
        examples += n
        steps += 1
        norm_total += float(norm)
    if not steps:
        raise ValueError("No readable training samples")
    return dict(total=totals[0]/examples, l1=totals[1]/examples, mse=totals[2]/examples,
                gradient_norm=norm_total/steps, steps=steps, n=examples)


def load_processors(config):
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(config.audio_name, revision=config.audio_revision, token=False)
    tokenizer = BertTokenizerFast.from_pretrained(config.text_name, revision=config.text_revision, token=False)
    return feature_extractor, tokenizer


def save_checkpoint(path, model, args, epoch, metrics):
    # Pin resolved HF commit hashes so 'main' cannot silently change at inference.
    config = asdict(model.config)
    config["audio_revision"] = getattr(model.audio_encoder.config, "_commit_hash", None) or config["audio_revision"]
    config["text_revision"] = getattr(model.text_encoder.config, "_commit_hash", None) or config["text_revision"]
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()
             if not k.startswith(("audio_encoder.", "text_encoder."))}
    checkpoint = dict(format_version=1, model_config=config, trainable_state=state,
                      data_config={key: getattr(args, key) for key in
                                   ("max_audio_sec", "max_text_tokens", "id_col", "audio_col", "text_col", "score_col")},
                      epoch=epoch, metrics=metrics, training_args=vars(args))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    model = GrammarModel(ModelConfig(**checkpoint["model_config"]))
    expected = {k for k in model.state_dict() if not k.startswith(("audio_encoder.", "text_encoder."))}
    if set(checkpoint["trainable_state"]) != expected:
        raise ValueError("Checkpoint is missing trainable keys or contains unexpected keys")
    result = model.load_state_dict(checkpoint["trainable_state"], strict=False)
    if result.unexpected_keys or any(not k.startswith(("audio_encoder.", "text_encoder.")) for k in result.missing_keys):
        raise ValueError("Invalid checkpoint state")
    return model.eval(), checkpoint


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train_csv", required=True)
    p.add_argument("--val_csv", required=True)
    p.add_argument("--audio_root", default=None, help="Default: each CSV's parent directory")
    p.add_argument("--checkpoint", default="checkpoint.pt")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_audio_sec", type=float, default=10.0)
    p.add_argument("--max_text_tokens", type=int, default=128)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--audio_model", default="facebook/wav2vec2-base-960h")
    p.add_argument("--text_model", default="bert-base-uncased")
    p.add_argument("--audio_revision", default="main")
    p.add_argument("--text_revision", default="main")
    p.add_argument("--sequence_lr", type=float, default=1e-5)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--l1_weight", type=float, default=0.5)
    p.add_argument("--mse_weight", type=float, default=0.5)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--clip_norm", type=float, default=1.0)
    for name, default in [("id_col", "id"), ("audio_col", "audio"), ("text_col", "transcript"), ("score_col", "score")]:
        p.add_argument(f"--{name}", default=default)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0 or args.threads < 1:
        p.error("epochs, batch_size, threads must be positive; num_workers nonnegative")
    for name in ("sequence_lr", "head_lr", "clip_norm"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            p.error(f"{name} must be positive and finite")
    if any(not math.isfinite(x) or x < 0 for x in (args.l1_weight, args.mse_weight)) or args.l1_weight + args.mse_weight <= 0:
        p.error("loss weights must be finite, nonnegative, with positive sum")
    if not 0 <= args.dropout < 1 or not 0 <= args.warmup_ratio < 1:
        p.error("dropout and warmup_ratio must be in [0,1)")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    config = ModelConfig(args.audio_model, args.text_model, args.audio_revision,
                         args.text_revision, args.d, args.dropout)
    model = GrammarModel(config).cpu()
    optimizer = build_optimizer(model, args.sequence_lr, args.head_lr)
    feature_extractor, tokenizer = load_processors(config)
    collator = GrammarCollator(feature_extractor, tokenizer, args.max_text_tokens)
    columns = {k: getattr(args, k) for k in ("id_col", "audio_col", "text_col", "score_col")}
    train_data = GrammarDataset(args.train_csv, args.audio_root, True, args.max_audio_sec, **columns)
    val_data = GrammarDataset(args.val_csv, args.audio_root, False, args.max_audio_sec, **columns)
    train_data.audit_training_payloads()
    train_loader = make_loader(train_data, collator, args.batch_size, args.num_workers, args.seed, shuffle=True)
    val_loader = make_loader(val_data, collator, args.batch_size, args.num_workers, args.seed+1)
    scheduler = make_scheduler(optimizer, args.epochs*len(train_loader), args.warmup_ratio)
    print("CPU ONLY; LR rationale: conservative sequence-adapter updates (default 1e-5); "
          "faster layer-mixture/gate/head calibration (default 1e-3). Equal L1/MSE "
          "weights balance robust absolute error and stronger large-error penalties.", flush=True)
    for epoch in range(1, args.epochs+1):
        losses = train_epoch(model, train_loader, optimizer, scheduler, args.l1_weight, args.mse_weight, args.clip_norm)
        metrics, _ = evaluate(model, val_loader)
        print(f"EPOCH {epoch}: total={losses['total']:.6f} L1={losses['l1']:.6f} MSE={losses['mse']:.6f} "
              f"gradient_norm(preclip_mean)={losses['gradient_norm']:.6f} steps={losses['steps']} "
              f"val_Pearson={metrics['pearson']:.6f} val_RMSE={metrics['rmse']:.6f} n={metrics['n']}", flush=True)
        save_checkpoint(args.checkpoint, model, args, epoch, metrics)
        print(f"SAVED {args.checkpoint}", flush=True)


if __name__ == "__main__":
    main()
