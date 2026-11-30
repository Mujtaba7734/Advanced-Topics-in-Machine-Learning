import types
import unittest

import torch

from pa4.spec_model import generate


class FakeCache:
    def __init__(self):self.length=0
    def get_seq_length(self):return self.length
    def crop(self,n):self.length=n


class FakeModel(torch.nn.Module):
    def __init__(self,probs):
        super().__init__()
        self.register_parameter("anchor",torch.nn.Parameter(torch.zeros(())))
        self.register_buffer("logits",torch.tensor(probs).log())
    def forward(self,input_ids,past_key_values,use_cache,cache_position,position_ids):
        assert past_key_values.length==int(cache_position[0])
        assert input_ids.shape[1]==len(cache_position)
        past_key_values.length+=input_ids.shape[1]
        return types.SimpleNamespace(logits=self.logits[input_ids])


class CachedSampler(unittest.TestCase):
    def test_rollback_bonus_and_length(self):
        p=FakeModel([[.7,.2,.1],[.3,.6,.1],[.2,.2,.6]])
        q=FakeModel([[.1,.8,.1],[.8,.1,.1],[.1,.8,.1]])
        saw_reject=saw_bonus=False
        for seed in range(100):
            result=generate(p,q,[0],2,5,seed,cache_factory=lambda _:FakeCache())
            self.assertEqual(len(result["tokens"]),5)
            for round in result["rounds"]:
                self.assertEqual(round["target_cache_length"],round["draft_cache_length"])
            saw_reject|=any(x["rejected"] for x in result["rounds"])
            saw_bonus|=any(x["bonus"] for x in result["rounds"])
        self.assertTrue(saw_reject)
        self.assertTrue(saw_bonus)


if __name__=="__main__":unittest.main()
