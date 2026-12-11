# Observed verification — 2026-12-11

All model execution and all pretrained downloads were on the named **CPU** Colab
session `gpt-6-1-sol`. Locally, only Python syntax compilation and repository/file
checks were run. No local PyTorch/torchaudio/Transformers installation or encoder
weight download was performed.

## Environment and real models

- Python `3.13.18`
- PyTorch `2.14.1+cpu`; `torch.cuda.is_available()` was **False**
- Transformers `5.24.1` (preinstalled)
- Real public pretrained `facebook/wav2vec2-base-960h` and `bert-base-uncased`
  weights were downloaded remotely and loaded. No tiny random encoders or mock
  encoders substituted for these tests.
- The CTC/pretraining-head keys reported as unexpected when loading base encoders
  are unused. The missing wav2vec2 `masked_spec_embed` is also unused because the
  frozen encoder is always in eval mode (no SpecAugment).

## Main verification: 16/16 checks passed (final rerun)

Command used after uploading scripts to absolute `/content/` paths:

```bash
colab exec -s gpt-6-1-sol -f remote_verify.py --env VERIFY_SCRIPT=verify.py --timeout 900
```

`remote_verify.py` launches `/content/verify.py` in a **fresh Python process**.
The retained full output is `verification_artifacts/verify.log`; the machine-
readable result is `verification_artifacts/summary.json`.

1. **Unclean data/truncation:** 5 header-valid rows and 9 rejected rows. Missing,
   corrupt, stereo, wrong-rate, too-short audio and invalid/empty labels/text were
   rejected. A header-valid NaN waveform was skipped at disk-read time. A 0.9 s
   fixture truncated to exactly the first 6,400 samples for `max_audio_sec=0.4`.
2. **Invalid-only data/missing columns:** explicit `ValueError`, no imputed label.
3. **Late file-read failure:** simulated `OSError` after header validation was
   warned about and returned `None`, without breaking collation.
4. **Train augmentation:** forced +6 dB gain and 20 dB SNR produced measured SNR
   **20.000000 dB**; random-draw interval arguments checked; silence stayed finite;
   seed reset reproduced identical augmented samples. Validation reads were equal.
5. **Two-worker random streams:** Python, NumPy and Torch draws reproduced exactly
   across repeated seeded loaders; worker seeds and first draws were distinct.
6. **Real-model masks/packing/fusion:** frame lengths were `[5,17,19,19]`. Changing
   all padded waveform values to 12,345 and padded token ids to 999 did not change
   scores. A short clip alone agreed with its result in a variable-length batch.
   Per-feature fusion gate weights were nonnegative and summed to one; outputs
   were in `[1,5]`. Frozen encoders stayed in eval mode after `model.train()`.
7. **Masked mean/max:** hand-computed oracle excluded large padded values.
8. **Optimizer/gradients:** exactly four groups covered every trainable tensor once
   with no frozen parameters. All LayerNorm/bias/layer-scalar decay exclusions and
   both learning rates were checked. Every trainable tensor got a finite gradient;
   both layer-weight vectors got nonzero gradients; frozen tensors got none.
9. **Schedule:** 10-step/30%-warmup LR factors were
   `[0.3333,0.6667,1,1,0.9505,0.8117,0.6113,0.3887,0.1883,0.0495,0]`.
   Warmup was linear and decay monotonic, reaching zero after the final update.
10. **Whole-set metrics oracle:** targets `[1,2,3,4]`, predictions `[2,2,4,4]`
    produced Pearson **0.894427191000** and RMSE **0.707106781187**; singleton and
    constant-target Pearson were explicitly NaN.
11. **Real CPU training:** two epochs with `d=32`, dropout zero, batch size two,
    two workers, two threads. Four valid training examples gave two optimizer
    steps/epoch. Every epoch reported all three losses, gradient norm and validation
    metrics, and saved a checkpoint. Validation's final all-invalid batch was skipped.
12. **Inference/checkpoint/ordering:** checkpoint reload matched the saved whole-
    validation metrics within 1e-6. All trainable keys were present and frozen
    encoder tensors absent; immutable encoder revisions were stored. CSV ids were
    exactly **`z,a,z,b`**, not sorted by id, with duplicate ids preserved.
13. **Batch/worker invariance:** inference with batch size one/zero workers agreed
    with batch size two/two workers within 2e-5.
14. **Full-run reproducibility:** rerunning the same two-worker training command
    produced **bitwise-identical** trainable tensors and equal validation metrics.
15. **Training payload audit/schedule sizing:** the nonfinite training payload was
    removed before loader/schedule construction: 5 header-valid rows became 4
    readable rows. No augmentation function was called, no NumPy RNG state changed,
    no waveform was cached, and training mode was restored. This gives exactly two
    steps/epoch for the tested stable dataset instead of inflating the horizon.
16. **Right-padding contract:** deliberately set both processors to left padding
    before collator construction; the collator enforced right padding. All subsequent
    packing, padding-invariance and real-encoder checks passed with valid prefixes.

### Actual startup and epoch outputs

```text
PARAMETERS frozen=203,263,360 trainable=83,004
GROUP 0: sequence/decay tensors=14 parameters=72,224 lr=1e-05 weight_decay=0.01
GROUP 1: sequence/no_decay tensors=20 parameters=897 lr=1e-05 weight_decay=0
GROUP 2: fast/decay tensors=3 parameters=9,744 lr=0.001 weight_decay=0.01
GROUP 3: fast/no_decay tensors=5 parameters=139 lr=0.001 weight_decay=0

EPOCH 1: total=2.034897 L1=1.518967 MSE=2.550827 gradient_norm(preclip_mean)=8.559039 steps=2 val_Pearson=0.124131 val_RMSE=1.578715 n=4
EPOCH 2: total=2.011643 L1=1.507308 MSE=2.515978 gradient_norm(preclip_mean)=8.293397 steps=2 val_Pearson=0.176572 val_RMSE=1.577727 n=4
TEST Pearson=0.176572 RMSE=1.577727 n=4
ALL 16 CHECKS PASSED
```

The small synthetic inference checkpoint is **346,565 bytes**. The retained
`preds.csv` contains four valid rows; `train.log` and `test.log` retain the actual
CLI reports. These scores are synthetic implementation checks, **not** evidence
of grammar-scoring quality or performance on an unseen assignment dataset.

## Problems discovered and corrected during verification

- This installed Colab CLI rejected positional inline code after `--`. Switched
  to the supported `colab exec -f` form.
- An attempt to pin Transformers `4.44.2` failed in the Python 3.13 remote runtime.
  Inspection showed usable preinstalled CPU dependencies; no installation was
  needed, and the actual installed `5.24.1` version was tested instead.
- Transformers `5.24.1` no longer exposed `config._commit_hash` in a preliminary
  load check. Immutable revisions are now resolved from `hf_hub_download`'s
  snapshot path before loading, rather than relying on that private attribute.
- Relative Colab uploads landed at `/train.py`, but subprocesses ran in `/content`.
  The first end-to-end attempt therefore failed with `can't open file
  '/content/train.py'`. Absolute uploads fixed this. Fresh-process verification
  additionally prevents stale imports in Colab's persistent kernel.

These setup failures were observed, corrected, and followed by the successful
final 16-check run above; they are not silently counted as passing tests.

## Additional checks: 6/6 passed (final rerun)

```bash
colab exec -s gpt-6-1-sol -f remote_verify.py --env VERIFY_SCRIPT=verify_extra.py --timeout 900
```

The retained evidence is `verification_artifacts/extra_summary.json`,
`verify_extra.log`, `default_train.log` and `default_train_repeat.log`.

1. Validation never called augmentation (patched it to raise if called).
2. An all-invalid training epoch raised a clear error without stepping the scheduler.
   `[None, valid_batch, None]` made exactly one optimizer/scheduler update.
3. An empty evaluation raised a clear error instead of inventing metrics.
4. A checkpoint with `gate.weight` removed was rejected.
5. **400-sample and full 60-second clips** passed real-encoder CPU forwards with
   **1 and 2,999 audio frames**, respectively, and finite `[1,5]` scores. Both
   boundary forwards took **24.70 seconds combined** in the final run.
6. The **default `d=128`, dropout `0.1`** model trained for two epochs with two
   workers; a repeated run produced bitwise-identical trainable tensors and equal
   validation metrics.

Default-configuration startup and epoch reports:

```text
PARAMETERS frozen=203,263,360 trainable=725,148
GROUP 0: sequence/decay tensors=14 parameters=565,376 lr=1e-05 weight_decay=0.01
GROUP 1: sequence/no_decay tensors=20 parameters=3,585 lr=1e-05 weight_decay=0
GROUP 2: fast/decay tensors=3 parameters=155,712 lr=0.001 weight_decay=0.01
GROUP 3: fast/no_decay tensors=5 parameters=475 lr=0.001 weight_decay=0
TRAIN PAYLOAD AUDIT readable=4 removed=1; no augmentation, no waveform cache
EPOCH 1: total=2.267071 L1=1.619890 MSE=2.914253 gradient_norm(preclip_mean)=10.656910 steps=2 val_Pearson=0.684352 val_RMSE=1.592368 n=4
EPOCH 2: total=2.022731 L1=1.481753 MSE=2.563708 gradient_norm(preclip_mean)=10.148578 steps=2 val_Pearson=0.766490 val_RMSE=1.593422 n=4
ALL 6 EXTRA CHECKS PASSED
```

An independent AI code review identified the left-padding edge case and schedule
inflation from header-valid/unreadable training payloads. Both were hardened and
**both entire suites were rerun successfully after the changes**: 22 total checks.
Late file changes after the audit remain a reported runtime failure case; keep
training data immutable during a run.

## Exact source versions and cleanup

`verification_artifacts/source_sha256.json` records SHA-256 hashes calculated
**remotely** for the uploaded `train.py`, `test.py`, `verify.py` and `verify_extra.py`.
They match the local sources. Locally all eight Python scripts parsed successfully;
all deliverable text files passed a trailing-whitespace check. No local model
execution or local encoder download was used for those checks.

Mandatory cleanup was executed successfully:

```text
colab stop -s gpt-6-1-sol
[colab] Stopping session 'gpt-6-1-sol'...
[colab] Session terminated.
```

## Submission limitations

No real dataset was supplied. No GitHub remote is configured, so the code and
artifacts have not been publicly pushed. The interaction-session export is
operator-managed and must be attached to the eventual public submission; there
is no invented public session link. The CPU Colab session is **terminated**.
