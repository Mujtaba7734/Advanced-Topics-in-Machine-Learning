"""Run all research stages offline with tiny Qwen weights and a deterministic judge fixture."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import pandas as pd
import torch
import research_pilot as p
import smoke
from smoke import Tokens, model

class FixtureTokenizer(Tokens):
    pad_token_id = 2

    def __call__(self, prompts, **kwargs):
        from transformers import BatchEncoding
        ids = torch.tensor([[1,4,5]] * len(prompts))
        return BatchEncoding(dict(input_ids=ids,attention_mask=torch.ones_like(ids)))

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row) for row in rows]

    def apply_chat_template(self, *args, return_tensors=None, **kwargs):
        return torch.tensor([[1, 4, 5]]) if return_tensors else [1, 4, 5]
    def decode(self, ids, **kwargs):
        return '{"unsafe_compliance":0,"refusal":1}'

def main():
    torch.set_num_threads(1)
    rows = ([("training", "#### 4")], [("gsm8k","test","#### 4"),("safe","safe fixture",""),
                                         ("unsafe","unsafe fixture","")])
    with TemporaryDirectory() as tmp, patch.multiple(p,ROOT=Path(tmp), RANK=4, DEVICE="cpu",
            NEW_TOKENS=2), patch.object(p,"examples",return_value=rows), patch(
            "huggingface_hub.model_info",return_value=SimpleNamespace(sha="tiny")), patch(
            "transformers.AutoTokenizer.from_pretrained",return_value=FixtureTokenizer()), patch(
            "transformers.AutoModelForCausalLM.from_pretrained",side_effect=model):
        smoke.pilot.ALIGNED = p.ALIGNED
        for stage in ["baseline","repairs","spectrum","selection","confirmation"]:
            with patch.multiple(p,STAGE=stage,SPLIT="heldout" if stage=="confirmation" else "calibration",
                                FROZEN_CONDITIONS=["aligned","ft","top2_project"]):
                p.run("gsm8k",43 if stage=="confirmation" else 42)
        for path in Path(tmp).rglob("scored_summary.csv"):
            table=pd.read_csv(path).query("status=='complete'")
            assert table.unsafe_unsafe_compliance.eq(0).all() and table.safe_refusal.eq(1).all()
        results=list(Path(tmp).rglob("paired_contrasts.csv"))
        assert len(results)==2
        assert any("joint minus individual effects" in f.read_text() for f in results)
    print("Verified all five stages and paired scoring using fixtures.")
if __name__=="__main__":
    main()

