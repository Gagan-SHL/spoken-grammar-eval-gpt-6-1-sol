# Spoken grammar scoring — CPU PyTorch

`train.py` contains the dataset, collator, complete model, optimizer, schedule,
training, metrics and checkpoint functions. `test.py` imports those definitions
from the adjacent `train.py` so inference cannot silently diverge from training.
No GPU code or automatic speech recognition is used: transcripts are supplied.

## Data contract

Supply separate training and validation CSVs, for example:

```csv
id,audio,transcript,score
clip_001,clips/001.wav,I went to the store yesterday.,4
clip_002,clips/002.wav,She go to school every day.,2
```

- Default columns: `id`, `audio`, `transcript`, `score`. Training accepts
  `--id_col`, `--audio_col`, `--text_col`, `--score_col` to rename them; inference
  restores those names from the checkpoint.
- Relative audio paths are resolved against each CSV's directory, or against
  `--audio_root` if supplied. Absolute paths also work.
- Scores must be finite integers in `[1,5]`. Empty ids/transcripts/paths,
  missing/corrupt files, stereo/non-16-kHz WAVs, and clips shorter than 400 samples
  are reported and rejected. This pipeline deliberately does **not** silently
  resample, downmix, impute labels, or invent transcripts.
- Header validation uses `soundfile.info`; full waveform data is read lazily in
  `__getitem__`, limited to the **first** `--max_audio_sec` seconds, before gain,
  noise, and wav2vec2 feature-extractor normalization. Default 10 seconds limits
  CPU attention cost; use `--max_audio_sec 60` to retain the entire allowed clip.
- A file can still fail at read time or contain NaN/Inf. Before constructing the
  training loader/schedule, a streaming payload audit requests each training item
  once with augmentation off and keeps **metadata only** for readable samples.
  This costs one extra truncated disk read per training clip, avoids inflated
  scheduler horizons, and does not cache waveforms or consume augmentation RNG.
  Later failures are warned about and dropped by the collator; completely invalid
  batches are skipped. An entirely invalid manifest or an epoch with no readable
  samples fails clearly. Keep dataset files stable during training.
- Predictions retain **valid rows' original CSV order**, including duplicate ids.
  Rejected rows do not appear in `preds.csv`; no fake predictions are emitted.
  Metrics report the actual evaluated sample count.
- Keep train/validation/test speaker or recording groups disjoint when creating
  splits. No real assignment dataset was provided here.

## Run

**Do not install these dependencies or download encoder weights on the constrained
local machine.** The commands below are for the requested CPU Colab runtime or
another adequately provisioned CPU machine.

```bash
python3 -m pip install -r requirements.txt
python3 train.py --train_csv data/train.csv --val_csv data/val.csv \
  --epochs 3 --batch_size 2 --num_workers 2 --threads 2 \
  --max_audio_sec 10 --checkpoint checkpoint.pt
python3 test.py --checkpoint checkpoint.pt --csv data/test.csv \
  --batch_size 2 --num_workers 2 --output preds.csv
```

All computation stays on CPU. The pretrained weights are roughly 0.8 GB combined
and remain in the HuggingFace cache, not in this repository. Public models are
loaded with `token=False`, so no HuggingFace secret is required.

## Architecture and design decisions

1. **Frozen wav2vec2:** `facebook/wav2vec2-base-960h`, all returned hidden states
   (initial convolutional representation plus 12 Transformer layers), combined
   by a trainable softmax of 13 scalars. Project to `d=128`, one four-head
   Transformer encoder layer with an audio key-padding mask, then masked learned
   attention pooling. Keep the transformed frame sequence.
2. **Frozen BERT:** `bert-base-uncased`, 13 returned hidden states, another
   trainable softmax mixture. Project to `d`, use an unsorted **packed**
   bidirectional GRU (`d/2` per direction), masked mean/max pooling, concatenate
   and project to `d`. Keep the GRU token sequence. Maximum text length defaults
   to 128 tokens including special tokens.
3. **Cross-attention:** text token queries, audio frame keys/values, four heads,
   audio key-padding mask, text residual + LayerNorm, masked text mean pooling.
4. **Fusion:** concatenate `a,t,c`, map to `3*d` logits, reshape to `[B,3,d]`,
   softmax over **sources** (dimension 1), and sum the weighted vectors. Thus each
   feature dimension has three nonnegative weights summing to one.
5. **Head:** a two-linear-layer GELU/dropout MLP with one output;
   `score = 1 + 4*sigmoid(logit)` keeps scores within `[1,5]`. This is differentiable
   during training, unlike post-hoc clipping; reaching the exact endpoints may
   require numerical saturation.

Encoder parameters have `requires_grad=False`, inference uses `no_grad`, and
both encoders remain in eval mode even when the trainable model enters train mode.
**Layer mixing happens outside `no_grad`** so both sets of mixture scalars learn.

**Important padding detail:** wav2vec2-base has temporal GroupNorm in its feature
extractor. Feeding padded waveforms in a single encoder batch can contaminate
valid frames even with an attention mask. Each clip is therefore encoded without
waveform padding; frame sequences are padded only afterwards. This costs some
throughput but provides correct single-clip/batched behavior. BERT uses its input
attention mask; packing prevents padded tokens affecting either GRU direction.
The collator explicitly enforces **right padding** for both processors, including
when a supplied local tokenizer defaults to left padding.

### Loss, optimizer, schedule

`loss = --l1_weight * L1 + --mse_weight * MSE`, defaults `0.5` and `0.5`.
Equal weights combine robustness of absolute error with the stronger penalty
MSE assigns to large mistakes on the same bounded score scale. Negative,
nonfinite, or jointly zero weights are rejected.

AdamW has **exactly four groups**:

| Group | Learning rate | Weight decay |
|---|---:|---:|
| Sequence/projections, decay | `--sequence_lr` = 1e-5 | 0.01 |
| Sequence/projections, no decay | 1e-5 | 0 |
| Layer scalars/gate/head, decay | `--head_lr` = 1e-3 | 0.01 |
| Layer scalars/gate/head, no decay | 1e-3 | 0 |

The conservative sequence rate limits large changes in high-capacity sequence
adapters; the faster rate learns source mixtures and score calibration quickly.
Both rates are configurable. Biases (including GRU and attention bias naming),
all LayerNorm parameters, and layer-weight scalars have zero decay.

A `LambdaLR` schedule uses linear warmup (`--warmup_ratio 0.1`) then cosine decay.
It starts at a positive warmup fraction and is stepped **once after each actual
optimizer update**. Its horizon is `epochs * len(train_loader)` **after** the
unaugmented training-payload audit removes unreadable clips. Stable dataset files
therefore give the exact update count, including a partial final batch. If files
change or fail after the audit, skipped all-invalid batches do not step it; such
late failures can shorten the run relative to the planned endpoint and are warned
about. For tiny runs there is at most `total_steps-1` warmup steps.
Gradient clipping defaults to 1.0; logs report
the **mean pre-clipping global gradient norm per optimizer step**, and sample-
weighted epoch total/L1/MSE losses. Validation Pearson and RMSE are computed from
all validation predictions, not averaged batch metrics. Undefined Pearson for
constant targets/predictions or fewer than two samples is explicitly `nan`.

### Checkpoints

Each epoch atomically writes `--checkpoint`. It contains every non-encoder state
key, model/data configuration, epoch, training arguments and validation metrics.
Resolved immutable HuggingFace model revisions are saved and reused on inference.
Frozen pretrained tensors are **not duplicated** into the checkpoint. This is an
inference checkpoint, not a complete optimizer/RNG training-resume snapshot.
The inference loader uses CPU mapping, `weights_only=True`, and validates the
trainable-key set. Keep access to the pinned encoder cache or Hub at inference.

## Verification

`verify.py` generates synthetic variable-length WAVs and transcripts, loads the
**real** frozen encoders, runs architecture/data/optimizer oracles, trains for two
CPU epochs with two workers, reloads the checkpoint, runs inference, compares CSV
metrics with validation, compares batch sizes/workers, and repeats the entire
training run to check bitwise reproducibility. See `VERIFICATION.md` and retained
artifacts for observed results. Synthetic results test implementation correctness,
**not real grammar-scoring accuracy**.

The Colab CLI used here expects `exec -f`; its installed version does not accept
inline positional code after `--`. Relative uploads land at `/`, so use absolute
`/content/...` paths for scripts launched from `/content`:

```bash
colab new -s gpt-6-1-sol
colab upload -s gpt-6-1-sol train.py /content/train.py
colab upload -s gpt-6-1-sol test.py /content/test.py
colab upload -s gpt-6-1-sol verify.py /content/verify.py
colab upload -s gpt-6-1-sol verify_extra.py /content/verify_extra.py
colab exec -s gpt-6-1-sol -f remote_setup.py --timeout 180
colab exec -s gpt-6-1-sol -f remote_verify.py --env VERIFY_SCRIPT=verify.py --timeout 900
colab exec -s gpt-6-1-sol -f remote_verify.py --env VERIFY_SCRIPT=verify_extra.py --timeout 900
# Download the small summary/logs/checkpoint/preds if needed.
colab stop -s gpt-6-1-sol
```

`remote_setup.py` reports preinstalled versions without installing anything.
`remote_prepare.py` is an optional real-encoder loading check. `remote_verify.py`
launches a fresh Python process so Colab's persistent imported modules cannot
cause verification to use stale code.

## Public submission and AI interaction evidence

The requested deliverables and verification evidence are in this working tree.
No GitHub remote is configured here; public publication has not been performed.
The operator states that the interaction transcript will be exported automatically.
Include that exported interaction data with the public submission (or provide its
publicly shareable link). No fabricated session URL or secret/token is included.
