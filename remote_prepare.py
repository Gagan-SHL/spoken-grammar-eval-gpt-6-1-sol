"""Remote-only import/download check (real pretrained weights; no local downloads)."""
import os
import sys
from pathlib import Path
print("REMOTE cwd", Path.cwd(), flush=True)
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, str(Path.cwd()))
import torch
from train import GrammarModel, ModelConfig, load_processors
print("Model classes imported", flush=True)
torch.set_num_threads(2)
model = GrammarModel(ModelConfig(d=32, dropout=0.0))
processors = load_processors(model.config)
print("REAL PRETRAINED READY", model.config.audio_revision,
      model.config.text_revision, flush=True)
