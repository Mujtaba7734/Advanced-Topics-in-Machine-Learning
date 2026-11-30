import math
import unittest

import torch

from pa4.attention import numerical_check
from pa4.compression import prune_rows,quantize_groupwise,per_window_nll
from pa4.kv import quantize_groups,dequantize_groups,channelwise_bytes,pack_unsigned,unpack_unsigned
from pa4.mqar import synthetic_example,validate_example,batch,Model,query_loss,grid,run_ids
from pa4.speculative import one_round
import numpy as np


class Mathematics(unittest.TestCase):
    def test_attention(self):
        result=numerical_check()
        for name in ("tiled","sdpa"):
            self.assertLess(result[name]["output_max_abs"],1e-5)
            self.assertLess(result[name]["gradient_max_abs"],1e-4)
        self.assertEqual(result["causal_future_max_abs"],0)
        self.assertLess(result["extreme_score_max_abs"],1e-5)

    def test_pruning_quantization(self):
        w=torch.arange(1,17,dtype=torch.float32).view(2,8)
        out,mask=prune_rows(w,.5)
        self.assertEqual(mask.sum().item(),8)
        self.assertEqual((out==0).sum().item(),8)
        _,mask=prune_rows(w,.5,structured_2of4=True)
        self.assertEqual(mask.view(2,2,4).sum(-1).unique().tolist(),[2])
        restored,meta=quantize_groupwise(w,4,4)
        self.assertEqual(meta["packed_bytes"],2*2*(2+4))
        self.assertLess((restored-w).abs().max().item(),1)

    def test_kv_pack(self):
        x=torch.arange(64,dtype=torch.uint8)%16
        self.assertTrue(torch.equal(unpack_unsigned(pack_unsigned(x,4),4,64),x))
        z=torch.arange(64,dtype=torch.float16).view(1,64)
        encoded=quantize_groups(z,4)
        self.assertEqual(encoded["packed"].numel()+encoded["metadata"].numel()*2,36)
        self.assertLess((dequantize_groups(encoded)-z).abs().max().item(),3)
        self.assertEqual(channelwise_bytes(1,1,1,63),2*(2*63))
        self.assertEqual(channelwise_bytes(1,1,1,64),2*36)
        self.assertEqual(channelwise_bytes(1,1,1,65),2*(36+2))

    def test_mqar(self):
        self.assertEqual(len(grid()),14)
        self.assertEqual(len(run_ids()),42)
        for regime in ("near","far","mixed"):
            examples=[synthetic_example(16,regime,6304+i) for i in range(2)]
            for example in examples: validate_example(example)
            ids,labels=batch(examples,"cpu")
            self.assertEqual((labels!=-100).sum().item(),32)
            model=Model("window")
            loss=query_loss(model(ids),labels)
            self.assertTrue(math.isfinite(loss.item()))

    def test_speculative_edges(self):
        p=lambda prefix:np.array([.8,.2])
        q=lambda prefix:np.array([.8,.2])
        tokens,stat=one_round([],p,q,2,np.random.default_rng(1),3)
        self.assertEqual(len(tokens),3)
        self.assertTrue(stat["bonus"])
        tokens,_=one_round([],p,q,4,np.random.default_rng(1),1)
        self.assertEqual(len(tokens),1)


if __name__=="__main__": unittest.main()
