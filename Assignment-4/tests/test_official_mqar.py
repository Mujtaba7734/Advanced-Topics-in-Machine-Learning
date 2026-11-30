import unittest
import os
from pathlib import Path

import torch

from pa4.mqar import Model,query_loss
from pa4.mqar_train import _staff_generator,_tensor_batch,_test_rows,_load_history


ASSETS=Path(os.environ.get("PA4_ASSET_ROOT",
    str(Path(__file__).resolve().parents[1]/"work"/"atml-pa4-datasets")))


class MQARCheckpointHistory(unittest.TestCase):
    def test_first_run_has_no_checkpoint(self):
        self.assertEqual(_load_history(None), {"train": [], "eval": {}})


@unittest.skipUnless((ASSETS/"scripts"/"mqar_generator.py").is_file(),"Course source not attached")
class OfficialMQAR(unittest.TestCase):
    def test_train_and_frozen_test_schema(self):
        source=_staff_generator(ASSETS)
        examples=[source.make_example("train",4,"far",i) for i in range(2)]
        ids,labels=_tensor_batch(examples,"cpu")
        self.assertEqual((labels!=-100).sum().item(),8)
        model=Model("dilated")
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        loss=query_loss(model(ids),labels)
        loss.backward();optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        rows=_test_rows(ASSETS,4)
        self.assertEqual(len(rows),3072)


if __name__=="__main__":unittest.main()
