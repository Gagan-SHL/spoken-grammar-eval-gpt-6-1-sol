#!/usr/bin/env python3
"""Additional boundary/error-path and default-configuration checks; remote CPU only."""
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, str(Path.cwd()))
import numpy as np
import soundfile as sf
import torch
from train import (GrammarCollator, GrammarDataset, build_optimizer, evaluate, load_checkpoint,
                   load_processors, make_loader, make_scheduler, seed_everything, train_epoch)

ROOT = Path("verification_artifacts")


def main():
    torch.set_num_threads(2)
    seed_everything(42)
    assert not torch.cuda.is_available()
    checks = []
    model, checkpoint = load_checkpoint(ROOT/"checkpoint.pt")
    processors = load_processors(model.config)
    collator = GrammarCollator(*processors, max_text_tokens=32)
    data = GrammarDataset(ROOT/"val.csv", max_audio_sec=0.4)
    with patch("train.augment_audio", side_effect=AssertionError("validation called augmentation")):
        assert data[0] is not None
    checks.append("Validation never calls augmentation")
    optimizer = build_optimizer(model, print_groups=False)
    scheduler = make_scheduler(optimizer, 2)
    before = scheduler.last_epoch
    try:
        train_epoch(model, [None, None], optimizer, scheduler, 0.5, 0.5, 1.0)
    except ValueError as exc:
        assert "No readable training samples" in str(exc)
    else:
        raise AssertionError("Entirely unreadable training epoch must fail")
    assert scheduler.last_epoch == before
    # Mixed skipped/valid batches must step once, not three times.
    stats = train_epoch(model, [None, collator([data[0]]), None], optimizer, scheduler, 0.5, 0.5, 1.0)
    assert stats["steps"] == 1 and scheduler.last_epoch == before+1
    checks.append("All-invalid/mixed batches: clear error or exactly one actual scheduler update")
    try:
        evaluate(model, [None])
    except ValueError:
        pass
    else:
        raise AssertionError("Empty evaluation must fail clearly")
    checks.append("Empty evaluation fails rather than fabricating metrics")
    broken = dict(checkpoint, trainable_state=dict(checkpoint["trainable_state"]))
    broken["trainable_state"].pop("gate.weight")
    torch.save(broken, ROOT/"broken_checkpoint.pt")
    try:
        load_checkpoint(ROOT/"broken_checkpoint.pt")
    except ValueError as exc:
        assert "missing trainable keys" in str(exc)
    else:
        raise AssertionError("Missing checkpoint tensor must fail")
    checks.append("Checkpoint rejects missing trainable tensors")
    sf.write(ROOT/"minimum.wav", np.zeros(400, np.float32), 16000)
    duration = 60
    t = np.arange(16000*duration) / 16000
    sf.write(ROOT/"full60.wav", (0.1*np.sin(2*np.pi*200*t)).astype(np.float32), 16000)
    with (ROOT/"boundary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "audio", "transcript", "score"])
        writer.writeheader()
        writer.writerows([dict(id="minimum", audio="minimum.wav", transcript="I am here.", score=3),
                          dict(id="full60", audio="full60.wav", transcript="I have been speaking for a minute.", score=4)])
    boundary = GrammarDataset(ROOT/"boundary.csv", max_audio_sec=60)
    model.eval()
    started = time.monotonic()
    with torch.no_grad():
        for index, expected_frames in [(0, 1), (1, 2999)]:
            scores, details = model(collator([boundary[index]]), return_details=True)
            assert details["audio_valid"].sum() == expected_frames
            assert torch.isfinite(scores).all() and torch.all((scores >= 1) & (scores <= 5))
    elapsed = time.monotonic()-started
    checks.append(f"400-sample/60-second CPU boundary forward passes: 1/2999 frames, bounded finite scores ({elapsed:.2f} s)")
    del model, optimizer, scheduler, processors, collator
    import gc
    gc.collect()
    command = [sys.executable, "train.py", "--train_csv", str(ROOT/"train.csv"), "--val_csv", str(ROOT/"val.csv"),
               "--epochs", "2", "--max_audio_sec", "0.4", "--max_text_tokens", "32", "--checkpoint", str(ROOT/"default_checkpoint.pt")]
    result = subprocess.run(command, capture_output=True, text=True)
    (ROOT/"default_train.log").write_text(result.stdout+result.stderr)
    print(result.stdout, flush=True)
    if result.returncode:
        print(result.stderr, flush=True)
        raise AssertionError("Default-dimension/dropout training failed")
    default_checkpoint = torch.load(ROOT/"default_checkpoint.pt", weights_only=True, map_location="cpu")
    assert default_checkpoint["model_config"]["d"] == 128
    assert default_checkpoint["model_config"]["dropout"] == 0.1
    first_state = default_checkpoint["trainable_state"]
    repeat = subprocess.run(command, capture_output=True, text=True)
    (ROOT/"default_train_repeat.log").write_text(repeat.stdout+repeat.stderr)
    assert repeat.returncode == 0, repeat.stderr
    default_repeat = torch.load(ROOT/"default_checkpoint.pt", weights_only=True, map_location="cpu")
    assert all(torch.equal(v, default_repeat["trainable_state"][k]) for k, v in first_state.items())
    assert default_repeat["metrics"] == default_checkpoint["metrics"]
    checks.append("Default d=128/dropout=0.1: two epochs with two workers, repeated training bitwise identical")
    summary = dict(checks=checks, default_metrics=default_checkpoint["metrics"], boundary_seconds=elapsed)
    (ROOT/"extra_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    for check in checks:
        print("PASS", check, flush=True)
    print(f"ALL {len(checks)} EXTRA CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
