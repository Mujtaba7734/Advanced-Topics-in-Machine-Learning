"""Packed KV cache primitives and exact byte formulas for 64-element groups."""
from __future__ import annotations

import math
import torch


def reference_bytes(layers:int,heads:int,head_dim:int,length:int,batch:int=1):
    return 4*batch*layers*heads*head_dim*length


def channelwise_bytes(layers:int,heads:int,head_dim:int,length:int,bits:int=4,batch:int=1):
    groups,tail=divmod(length,64)
    return 2*batch*layers*heads*head_dim*(groups*(64*bits//8+4)+2*tail)


def pack_unsigned(values:torch.Tensor,bits:int)->torch.Tensor:
    if bits not in (2,4,8): raise ValueError(bits)
    flat=values.to(torch.uint8).flatten()
    group=8//bits
    if flat.numel()%group: flat=torch.nn.functional.pad(flat,(0,group-flat.numel()%group))
    words=flat.view(-1,group)
    out=torch.zeros(words.shape[0],device=values.device,dtype=torch.uint8)
    for i in range(group): out|=(words[:,i]<<(i*bits))
    return out


def unpack_unsigned(packed:torch.Tensor,bits:int,count:int)->torch.Tensor:
    group=8//bits
    return torch.stack([(packed>>(i*bits))&((1<<bits)-1) for i in range(group)],dim=1).flatten()[:count]


def quantize_groups(x:torch.Tensor,bits:int,axis:int=-1):
    """Quantize complete groups; caller owns the FP16 tail and ordering."""
    x=x.movedim(axis,-1)
    if x.shape[-1]%64: raise ValueError("complete 64-element groups required")
    original=x.shape
    values=x.float().reshape(-1,64)
    minimum=values.amin(-1,keepdim=True)
    scale=((values.amax(-1,keepdim=True)-minimum)/(2**bits-1)).clamp_min(1e-8)
    codes=((values-minimum)/scale).round().clamp(0,2**bits-1).to(torch.uint8)
    packed=pack_unsigned(codes,bits)
    meta=torch.cat((scale.half(),minimum.half()),dim=-1)
    assert packed.numel()+meta.numel()*2 == values.shape[0]*(64*bits//8+4)
    return {"packed":packed,"metadata":meta,"shape":original,"axis":axis,"bits":bits}


def dequantize_groups(encoded:dict):
    count=math.prod(encoded["shape"])
    values=unpack_unsigned(encoded["packed"],encoded["bits"],count).float().reshape(-1,64)
    meta=encoded["metadata"].float()
    return (values*meta[:,0:1]+meta[:,1:2]).reshape(encoded["shape"]).movedim(-1,encoded["axis"]).half()


def retained_positions(length:int,budget:int,layers:int,heads:int,head_dim:int,
                       importance:torch.Tensor|None=None,sinks:int=8,recent:int=64):
    bytes_per_position=4*layers*heads*head_dim
    capacity=min(length,budget//bytes_per_position)
    fixed=set(range(min(sinks,length)))|set(range(max(0,length-recent),length))
    if len(fixed)>capacity:
        raise ValueError("Matched budget cannot retain required sink/recent safeguards")
    remaining=[i for i in range(length) if i not in fixed]
    if importance is None: ranking=remaining[::-1]
    else: ranking=sorted(remaining,key=lambda i:(-float(importance[i]),i))
    selected=sorted(fixed|set(ranking[:capacity-len(fixed)]))
    assert len(selected)*bytes_per_position<=budget
    return selected
