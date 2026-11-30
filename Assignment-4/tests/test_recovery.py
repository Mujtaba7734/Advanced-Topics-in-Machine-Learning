import hashlib
import json
import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pa4.training import save_checkpoint,restore_checkpoint
from pa4.core import mark_complete,restore,collect,save_progress,latest_progress,discover_previous_output


class Recovery(unittest.TestCase):
    def writable_temp_root(self):
        kaggle=Path("/kaggle/working")
        return kaggle if kaggle.is_dir() else Path(__file__).resolve().parents[1]

    def test_auto_previous_output_discovery(self):
        with tempfile.TemporaryDirectory(dir=self.writable_temp_root()) as d:
            root=Path(d)
            result=root/"old-kernel"/"pa4"/"evidence"
            result.mkdir(parents=True)
            self.assertEqual(discover_previous_output(root),result.parent)

    def test_interruption_same_weights(self):
        def run(path,split=False):
            random.seed(6304);np.random.seed(6304);torch.manual_seed(6304)
            model=torch.nn.Linear(3,2)
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            def steps(start,end):
                for step in range(start,end):
                    x=torch.randn(4,3)
                    y=model(x).square().mean()
                    y.backward();opt.step();opt.zero_grad()
            if split:
                steps(0,3)
                save_checkpoint(path,model,opt,None,None,3,3)
                model=torch.nn.Linear(3,2);opt=torch.optim.AdamW(model.parameters(),lr=.001)
                step,pos,_=restore_checkpoint(path,model,opt)
                self.assertEqual((step,pos),(3,3))
                steps(step,6)
            else: steps(0,6)
            return [p.detach().clone() for p in model.parameters()]
        with tempfile.TemporaryDirectory(dir=self.writable_temp_root()) as d:
            reference=run(Path(d)/"unused")
            resumed=run(Path(d)/"state.pt",True)
            for a,b in zip(reference,resumed):self.assertTrue(torch.equal(a,b))

    def test_readonly_previous_and_collection(self):
        with tempfile.TemporaryDirectory(dir=self.writable_temp_root()) as d:
            old,new=Path(d)/"old",Path(d)/"new"
            (old/"runs").mkdir(parents=True)
            source=old/"runs"/"a.json"
            source.write_text('{"loss":1}',encoding="utf-8")
            mark_complete(old,"smoke","a",[source],{})
            prior=source.read_bytes()
            self.assertEqual(restore(old,new),["a"])
            self.assertEqual(source.read_bytes(),prior)
            next_file=new/"runs"/"b.json"
            next_file.write_text('{"loss":2}',encoding="utf-8")
            mark_complete(new,"smoke","b",[next_file],{})
            self.assertEqual(collect(new)["validated_runs"],2)

    def test_versioned_partial_restoration(self):
        with tempfile.TemporaryDirectory(dir=self.writable_temp_root()) as d:
            old,new=Path(d)/"old",Path(d)/"new"
            for step in (1,2,3):
                save_progress(old,"train","r",step,lambda path,s=step:path.write_text(str(s)))
            self.assertEqual(latest_progress(old,"train","r").read_text(),"3")
            self.assertEqual(len(list((old/"evidence/partial_train").glob("*.json"))),2)
            restore(old,new)
            self.assertEqual(latest_progress(new,"train","r").read_text(),"3")
            self.assertEqual(collect(new)["validated_runs"],0)
            self.assertEqual(collect(new)["partial_checkpoints"],2)


if __name__=="__main__":unittest.main()
