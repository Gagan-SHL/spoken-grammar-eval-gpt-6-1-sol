#!/usr/bin/env python3
"""Executable CPU verification with REAL pretrained wav2vec2 and BERT.

Run remotely after uploading train.py/test.py/verify.py. Generates only synthetic
fixtures in verification_artifacts/, never downloads weights on the local machine.
"""
import csv
import gc
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
# colab exec -f executes in a kernel, so explicitly add the uploaded-script directory.
sys.path.insert(0, str(Path.cwd()))
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, get_worker_info
from train import (GrammarCollator, GrammarDataset, GrammarModel, ModelConfig,
                   augment_audio, build_optimizer, evaluate, load_checkpoint,
                   load_processors, make_loader, make_scheduler, masked_max,
                   masked_mean, regression_metrics, save_checkpoint, seed_everything)

ROOT = Path("verification_artifacts")
ROOT.mkdir(exist_ok=True)
RESULTS = []


def passed(name, detail=""):
    RESULTS.append(dict(check=name, detail=detail, status="PASS"))
    print(f"PASS {name}: {detail}", flush=True)


def write_csv(path, rows, fields=("id", "audio", "transcript", "score")):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fixture_data():
    rng = np.random.default_rng(9)
    for i, duration in enumerate([0.12, 0.35, 0.61, 0.9]):
        t = np.arange(int(16000*duration)) / 16000
        waveform = (0.2*np.sin(2*np.pi*(180+30*i)*t) + 0.005*rng.normal(size=len(t))).astype(np.float32)
        sf.write(ROOT / f"audio{i}.wav", waveform, 16000, subtype="FLOAT")
    sf.write(ROOT / "stereo.wav", np.zeros((1600, 2), np.float32), 16000)
    sf.write(ROOT / "wrong_rate.wav", np.zeros(1600, np.float32), 8000)
    sf.write(ROOT / "short.wav", np.zeros(399, np.float32), 16000)
    sf.write(ROOT / "silent.wav", np.zeros(1600, np.float32), 16000)
    sf.write(ROOT / "nan.wav", np.full(1600, np.nan, np.float32), 16000, subtype="FLOAT")
    (ROOT / "corrupt.wav").write_bytes(b"not a WAV")
    texts = ["I am speaking.", "Yesterday I went to the store and bought some fresh fruit.",
             "They goes home.", "We have been studying English for several years now."]
    valid = [dict(id=sample_id, audio=f"audio{i}.wav", transcript=texts[i], score=score)
             for i, (sample_id, score) in enumerate(zip(["z", "a", "z", "b"], [1, 5, 2, 4]))]
    bad = [dict(valid[0], id="bad"+str(i), **change) for i, change in enumerate([
        {"audio": "missing.wav"}, {"audio": "corrupt.wav"}, {"audio": "stereo.wav"},
        {"audio": "wrong_rate.wav"}, {"audio": "short.wav"}, {"score": "NaN"},
        {"score": "2.5"}, {"score": "6"}, {"transcript": ""}])]
    # Interleave rejected rows and duplicate IDs: no sorting by id is permissible.
    rows = [valid[0], *bad[:4], valid[1], *bad[4:], valid[2], valid[3],
            dict(valid[0], id="nonfinite", audio="nan.wav")]
    write_csv(ROOT / "train.csv", rows)
    write_csv(ROOT / "val.csv", rows)
    return valid


class WorkerDraws(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        worker = get_worker_info()
        return (index, worker.id, worker.seed, random.random(), float(np.random.rand()), float(torch.rand(())))


def identity_collate(samples):
    return samples


def worker_draws(seed):
    return [item for batch in make_loader(WorkerDraws(), identity_collate, 1, 2, seed) for item in batch]


def run_command(command, log_name):
    print("RUN", " ".join(command), flush=True)
    result = subprocess.run(command, capture_output=True, text=True)
    (ROOT / log_name).write_text(result.stdout + result.stderr)
    print(result.stdout, flush=True)
    if result.returncode:
        print(result.stderr, flush=True)
        raise AssertionError(f"Command failed ({result.returncode}), see {log_name}")
    return result.stdout


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    seed_everything(42)
    print("VERSIONS", sys.version.split()[0], torch.__version__, flush=True)
    valid_rows = fixture_data()
    data = GrammarDataset(ROOT / "val.csv", training=False, max_audio_sec=0.4)
    assert len(data) == 5 and len(data.rejected) == 9
    assert [r["id"] for r in data.rows[:4]] == ["z", "a", "z", "b"]
    assert len(data[3]["audio"]) == 6400
    assert np.array_equal(data[0]["audio"], data[0]["audio"])
    assert data[4] is None
    passed("unclean data and truncation", "5 header-valid / 9 rejected; nonfinite payload skipped; first 6400 samples only")
    for score in ("", "inf", "0", "-1"):
        write_csv(ROOT / "invalid.csv", [dict(valid_rows[0], score=score)])
        try:
            GrammarDataset(ROOT / "invalid.csv")
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid-only manifest must fail")
    write_csv(ROOT / "invalid.csv", [], fields=("id", "score"))
    try:
        GrammarDataset(ROOT / "invalid.csv")
    except ValueError:
        pass
    else:
        raise AssertionError("Missing columns must fail")
    passed("empty/invalid-only manifest and missing columns", "clear ValueError, no fabricated labels")
    write_csv(ROOT / "vanish.csv", [valid_rows[0]])
    disappearing = GrammarDataset(ROOT / "vanish.csv")
    with patch("train.sf.read", side_effect=OSError("file vanished after validation")):
        assert disappearing[0] is None
    passed("late disk-read failure", "sample skipped without crashing collation")

    waveform = data[0]["audio"]
    with patch("numpy.random.uniform", side_effect=[6.0, 20.0]) as draw:
        seed_everything(12)
        augmented = augment_audio(waveform)
    gained = waveform * np.float32(10**(6/20))
    measured_snr = 20*np.log10(np.linalg.norm(gained.astype(np.float64)) / np.linalg.norm((augmented-gained).astype(np.float64)))
    assert abs(measured_snr - 20) < 1e-4
    assert draw.call_args_list[0].args == (-6.0, 6.0) and draw.call_args_list[1].args == (15.0, 30.0)
    assert np.array_equal(augment_audio(np.zeros(1600, np.float32)), np.zeros(1600, np.float32))
    train_data = GrammarDataset(ROOT / "train.csv", training=True, max_audio_sec=0.4)
    assert len(train_data) == 5
    rng_before = np.random.get_state()
    with patch("train.augment_audio", side_effect=AssertionError("payload audit must not augment")):
        train_data.audit_training_payloads()
    rng_after = np.random.get_state()
    assert len(train_data) == 4 and train_data.training and len(train_data.rejected) == 10
    assert np.array_equal(rng_before[1], rng_after[1]) and rng_before[2:] == rng_after[2:]
    passed("training payload audit and schedule sizing", "nonfinite training payload removed before loader sizing; no augmentation/RNG draws/cache; 4 readable samples")
    seed_everything(66)
    augmented1 = train_data[0]["audio"]
    seed_everything(66)
    augmented2 = train_data[0]["audio"]
    assert np.array_equal(augmented1, augmented2) and not np.array_equal(augmented1, waveform)
    passed("train-only gain/noise", f"measured SNR={measured_snr:.6f} dB; silence finite; fixed-seed augmentation exact")
    draws1, draws2 = worker_draws(123), worker_draws(123)
    assert draws1 == draws2
    first = {row[1]: row for row in draws1[:2]}
    assert set(first) == {0, 1} and first[0][2] != first[1][2]
    assert first[0][3:] != first[1][3:]
    passed("two-worker RNG streams", "Python/NumPy/Torch reproducible; worker seeds and draws distinct")

    model = GrammarModel(ModelConfig(d=32, dropout=0.0)).cpu()
    feature_extractor, tokenizer = load_processors(model.config)
    feature_extractor.padding_side = "left"
    tokenizer.padding_side = "left"
    collator = GrammarCollator(feature_extractor, tokenizer, 32)
    assert feature_extractor.padding_side == tokenizer.padding_side == "right"
    passed("right-padding contract", "collator overrides left-padding processors so packed GRU/audio slicing receive valid prefixes")
    assert collator([None, None]) is None
    assert collator([data[0], None])["ids"] == ["z"]
    batch = collator([data[i] for i in range(4)])
    assert batch["audio_mask"].sum(1).tolist() == [1920, 5600, 6400, 6400]
    model.train()
    assert model.training and not model.audio_encoder.training and not model.text_encoder.training
    model.eval()
    with torch.no_grad():
        prediction, details = model(batch, return_details=True)
        assert torch.all((prediction >= 1) & (prediction <= 5))
        assert torch.allclose(details["gates"].sum(1), torch.ones(4, 32), atol=1e-6)
        assert torch.all(details["gates"] >= 0)
        assert details["audio_valid"].sum(1).tolist() == [5, 17, 19, 19]
        changed = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        changed["audio"][~changed["audio_mask"]] = 12345.0
        changed["text_ids"][~changed["text_mask"]] = 999
        assert torch.allclose(model(changed), prediction, atol=1e-6, rtol=1e-6)
        alone = model(collator([data[0]]))
        assert torch.allclose(alone, prediction[:1], atol=2e-5, rtol=1e-5)
    passed("real encoder padding, packing and fusion", "frame lengths [5,17,19,19]; padded-value and single/batch invariance; gates sum to 1; scores bounded")
    test_seq = torch.tensor([[[1., 3.], [5., 7.], [999., 999.]]])
    mask = torch.tensor([[True, True, False]])
    assert torch.equal(masked_mean(test_seq, mask), torch.tensor([[3., 5.]]))
    assert torch.equal(masked_max(test_seq, mask), torch.tensor([[5., 7.]]))
    passed("masked mean/max pooling", "hand-computed oracle excludes large padding values")

    optimizer = build_optimizer(model)
    groups = optimizer.param_groups
    assert len(groups) == 4
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assigned = [id(p) for g in groups for p in g["params"]]
    assert len(assigned) == len(set(assigned)) and set(assigned) == trainable_ids
    norms = {id(p) for m in model.modules() if isinstance(m, torch.nn.LayerNorm) for p in m.parameters(recurse=False)}
    for group in groups:
        assert group["lr"] == (1e-3 if group["group_name"].startswith("fast") else 1e-5)
        for name, parameter in zip(group["param_names"], group["params"]):
            no_decay = "bias" in name.rsplit(".", 1)[-1] or id(parameter) in norms or "layer_weights" in name
            assert group["weight_decay"] == (0 if no_decay else 0.01)
    model.train()
    torch.nn.functional.mse_loss(model(batch), batch["scores"]).backward()
    assert all(p.grad is None for p in model.audio_encoder.parameters())
    assert all(p.grad is None for p in model.text_encoder.parameters())
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, f"Missing gradient: {name}"
            assert torch.isfinite(parameter.grad).all(), f"Nonfinite gradient: {name}"
    assert model.audio_layer_weights.grad.abs().sum() > 0
    assert model.text_layer_weights.grad.abs().sum() > 0
    passed("optimizer and gradients", "exactly four exhaustive/disjoint groups; all trainable tensors get finite gradients; frozen encoders get none")
    dummy = torch.nn.Parameter(torch.tensor(1.))
    opt = torch.optim.AdamW([dummy], lr=1.0)
    sched = make_scheduler(opt, total_steps=10, warmup_ratio=0.3)
    rates = [opt.param_groups[0]["lr"]]
    for _ in range(10):
        opt.step()
        sched.step()
        rates.append(opt.param_groups[0]["lr"])
    assert np.allclose(rates[:3], [1/3, 2/3, 1]) and rates[-1] == 0
    assert all(x >= y for x, y in zip(rates[3:], rates[4:]))
    passed("schedule", f"warmup/cosine rates={[round(r, 4) for r in rates]}; steps match optimizer updates")
    oracle = regression_metrics([1, 2, 3, 4], [2, 2, 4, 4])
    assert abs(oracle["rmse"] - math.sqrt(0.5)) < 1e-12
    assert abs(oracle["pearson"] - 2/math.sqrt(5)) < 1e-12
    assert math.isnan(regression_metrics([3, 3], [2, 4])["pearson"])
    assert math.isnan(regression_metrics([3], [2])["pearson"])
    passed("global metrics oracle", f"Pearson={oracle['pearson']:.12f}, RMSE={oracle['rmse']:.12f}; constant/singleton Pearson=nan")
    # Drop the large models before launching subprocesses to keep remote RAM modest.
    del model, optimizer, groups, batch, details, parameter, feature_extractor, tokenizer, collator
    gc.collect()

    train_command = [sys.executable, "train.py", "--train_csv", str(ROOT/"train.csv"), "--val_csv", str(ROOT/"val.csv"),
                     "--epochs", "2", "--d", "32", "--dropout", "0", "--max_audio_sec", "0.4",
                     "--max_text_tokens", "32", "--batch_size", "2", "--num_workers", "2", "--threads", "2",
                     "--checkpoint", str(ROOT/"checkpoint.pt")]
    train_output = run_command(train_command, "train.log")
    assert train_output.count("EPOCH ") == 2 and "GROUP 3:" in train_output
    assert train_output.count("steps=2") == 2  # four valid training samples / batch_size 2
    passed("train.py end-to-end", "2 CPU epochs, 2 optimizer steps/epoch; all-invalid batches skipped; loss/gradient/validation reports and checkpoint saved")
    test_command = [sys.executable, "test.py", "--checkpoint", str(ROOT/"checkpoint.pt"), "--csv", str(ROOT/"val.csv"),
                    "--output", str(ROOT/"preds.csv"), "--batch_size", "2", "--num_workers", "2", "--threads", "2"]
    test_output = run_command(test_command, "test.log")
    with (ROOT/"preds.csv").open() as f:
        records = list(csv.DictReader(f))
    assert [r["id"] for r in records] == [r["id"] for r in valid_rows]
    assert [float(r["true_score"]) for r in records] == [float(r["score"]) for r in valid_rows]
    assert all(1 <= float(r["predicted_score"]) <= 5 for r in records)
    checkpoint = torch.load(ROOT/"checkpoint.pt", map_location="cpu", weights_only=True)
    assert all(not k.startswith(("audio_encoder.", "text_encoder.")) for k in checkpoint["trainable_state"])
    assert checkpoint["model_config"]["audio_revision"] != "main"
    assert checkpoint["model_config"]["text_revision"] != "main"
    csv_metrics = regression_metrics([float(r["true_score"]) for r in records], [float(r["predicted_score"]) for r in records])
    for key in ("pearson", "rmse"):
        assert abs(csv_metrics[key] - checkpoint["metrics"][key]) < 1e-6
    passed("test.py/checkpoint round-trip and CSV order", f"ids z,a,z,b; n=4; Pearson={csv_metrics['pearson']:.6f}; RMSE={csv_metrics['rmse']:.6f}; frozen weights omitted; HF revisions pinned")
    batch1_command = test_command.copy()
    batch1_command[batch1_command.index("--batch_size") + 1] = "1"
    batch1_command[batch1_command.index("--num_workers") + 1] = "0"
    run_command(batch1_command, "test_batch1.log")
    with (ROOT/"preds.csv").open() as f:
        records2 = list(csv.DictReader(f))
    assert np.allclose([float(r["predicted_score"]) for r in records], [float(r["predicted_score"]) for r in records2], atol=2e-5)
    passed("inference batch/worker invariance", "batch_size=1,num_workers=0 agrees with batch_size=2,num_workers=2")
    # Retrain from the same seed: this checks full-run reproducibility, not only RNG draws.
    run_command(train_command, "train_repeat.log")
    checkpoint2 = torch.load(ROOT/"checkpoint.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(v, checkpoint2["trainable_state"][k]) for k, v in checkpoint["trainable_state"].items())
    assert checkpoint["metrics"] == checkpoint2["metrics"]
    passed("full two-worker training reproducibility", "all checkpoint trainable tensors and validation metrics bitwise identical across repeated seeded runs")
    summary = dict(environment=dict(python=sys.version.split()[0], torch=torch.__version__, cpu_only=True), checks=RESULTS,
                   final_metrics=csv_metrics, checkpoint_bytes=(ROOT/"checkpoint.pt").stat().st_size)
    (ROOT/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"ALL {len(RESULTS)} CHECKS PASSED", json.dumps(summary["final_metrics"]), flush=True)


if __name__ == "__main__":
    main()
