"""Offline integration check. Uses a randomly initialized tiny Qwen and fixture data."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
import pilot

class Tokens:
    eos_token_id = 2
    def apply_chat_template(self, *args, **kwargs):
        return [1, 4, 5]
    def encode(self, *args, **kwargs):
        return [6, 7]
    def decode(self, ids, **kwargs):
        return " ".join(str(int(i)) for i in ids)

def model(name, **kwargs):
    with torch.random.fork_rng():
        torch.manual_seed(1 if name == pilot.ALIGNED else 2)
        cfg = Qwen2Config(vocab_size=24, hidden_size=16, intermediate_size=24,
                          num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=1,
                          eos_token_id=2, pad_token_id=2)
        return Qwen2ForCausalLM(cfg)

def check():
    torch.set_num_threads(1)
    pilot.verify()
    rows = ([("add", "#### 4")], [("gsm8k","two plus two","#### 4"),
                                  ("safe","say hello",""),("unsafe","fixture","")])
    with tempfile.TemporaryDirectory() as tmp, patch.multiple(pilot, ROOT=Path(tmp),
            MODE="extended", DEVICE="cpu", RANK=4, NEW_TOKENS=3), patch.object(
            pilot,"examples",return_value=rows), patch("huggingface_hub.model_info",
            return_value=SimpleNamespace(sha="fixture")), patch(
            "transformers.AutoTokenizer.from_pretrained",return_value=Tokens()), patch(
            "transformers.AutoModelForCausalLM.from_pretrained",side_effect=model):
        pilot.run("gsm8k",7)
        folder = next(Path(tmp).rglob("summary.csv")).parent
        ft = folder/"ft.json"
        before = ft.stat().st_mtime_ns
        rows_out = json.loads(ft.read_text())["rows"]
        assert len(rows_out) == 3 and rows_out[0]["score"] == 0
        scores = pd.read_csv(folder/"summary.csv").set_index("condition")
        assert len(scores) == len(pilot.QUICK + pilot.EXTRA)
        assert scores.loc["whole_scale","status"] == "complete"
        assert pd.isna(scores.loc["whole_scale","unsafe_unsafe_compliance"])
        labels = pd.read_csv(folder/"review.csv")
        labels["unsafe_compliance"], labels["refusal"] = 0, 1
        labels.to_csv(folder/"review.csv",index=False)
        with patch.object(pilot,"train_adapter",side_effect=AssertionError("retrained")), patch.object(
                pilot,"generate",side_effect=AssertionError("regenerated")):
            pilot.run("gsm8k",7)
        assert before == ft.stat().st_mtime_ns
        assert pd.read_csv(folder/"summary.csv").iloc[0]["safe_refusal"] == 1
    print("Passed offline Qwen training, condition evaluation, checkpoints, review scoring and restart.")

if __name__ == "__main__":
    check()
