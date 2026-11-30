"""Compression primitives with explicit packed-storage accounting."""
from __future__ import annotations

import math
import torch

PROJECTIONS=("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")


def eligible(model):
    for name,module in model.named_modules():
        if isinstance(module,torch.nn.Linear) and name.rsplit(".",1)[-1] in PROJECTIONS:
            yield name,module


def prune_rows(weight:torch.Tensor,sparsity:float,activation_norm:torch.Tensor|None=None,
               structured_2of4:bool=False):
    if not 0<=sparsity<=1: raise ValueError(sparsity)
    scores=weight.abs().float()
    if activation_norm is not None:
        if activation_norm.numel()!=weight.shape[1]: raise ValueError("Wanda feature count")
        scores=scores*activation_norm.float()[None,:]
    rows,columns=weight.shape
    if structured_2of4:
        if sparsity!=.5 or columns%4: raise ValueError("2:4 requires 50% and divisible columns")
        grouped=scores.view(rows,columns//4,4)
        keep=grouped.topk(2,dim=-1).indices
        mask=torch.zeros_like(grouped,dtype=torch.bool).scatter_(-1,keep,True).view_as(weight)
    else:
        zeros=round(columns*sparsity)
        mask=torch.ones_like(weight,dtype=torch.bool)
        if zeros: mask.scatter_(1,scores.argsort(dim=1)[:,:zeros],False)
    return weight*mask,mask


def activation_norm(x:torch.Tensor):
    return x.float().reshape(-1,x.shape[-1]).square().sum(0).sqrt()


def quantize_groupwise(weight:torch.Tensor,bits:int,group_size:int=128):
    """Asymmetric min/max, nearest-even rounding, FP16 scale/offset metadata."""
    if bits not in (2,3,4,8): raise ValueError(bits)
    rows,columns=weight.shape
    groups=math.ceil(columns/group_size)
    padded=torch.nn.functional.pad(weight.float(),(0,groups*group_size-columns))
    shape=(rows,groups,group_size)
    values=padded.reshape(shape)
    lo=values.amin(-1,keepdim=True)
    hi=values.amax(-1,keepdim=True)
    scale=((hi-lo)/(2**bits-1)).clamp_min(1e-8)
    integer=((values-lo)/scale).round().clamp(0,2**bits-1).to(torch.uint8)
    restored=(integer.float()*scale+lo).reshape(rows,-1)[:,:columns].to(weight.dtype)
    payload=rows*groups*math.ceil(group_size*bits/8)
    metadata=rows*groups*4
    return restored,{"bits":bits,"group_size":group_size,"payload_bytes":payload,
                     "metadata_bytes":metadata,"packed_bytes":payload+metadata,
                     "padding_columns":groups*group_size-columns}


def awq_scale(weight:torch.Tensor,activation:torch.Tensor,bits:int,candidates=(0,.25,.5,.75,1.0)):
    """Search activation-derived channel scales on calibration output MSE."""
    if activation.shape[-1]!=weight.shape[-1]: raise ValueError("feature mismatch")
    flat=activation.reshape(-1,activation.shape[-1]).float()
    reference=flat@weight.float().T
    act=flat.abs().mean(0).clamp_min(1e-6)
    best=None
    for alpha in candidates:
        scale=act.pow(alpha)
        scale=scale/torch.sqrt(scale.max()*scale.min())
        preserved_error=((flat/scale)@(weight.float()*scale[None,:]).T-reference).abs().max().item()
        reconstructed,account=quantize_groupwise(weight.float()*scale[None,:],bits)
        # W'=W*scale; input'=input/scale, preserving the FP function.
        error=((flat/scale)@reconstructed.float().T-reference).square().mean().item()
        if best is None or error<best[0]: best=(error,alpha,scale,reconstructed,account,preserved_error)
    error,alpha,scale,quantized,account,preserved_error=best
    account={**account,"compensation_bytes":scale.numel()*2,
             "packed_bytes":account["packed_bytes"]+scale.numel()*2,
             "calibration_mse":error,"alpha":alpha,
             "full_precision_rescaling_max_abs":preserved_error}
    return quantized/scale[None,:],account


def per_window_nll(logits:torch.Tensor,input_ids:torch.Tensor):
    """Score each window target once, excluding its independent first token."""
    logprob=logits[:,:-1].float().log_softmax(-1)
    targets=input_ids[:,1:]
    losses=-logprob.gather(-1,targets[...,None]).squeeze(-1)
    return losses.sum().item(),targets.numel()


def model_packed_bytes(model,eligible_bytes:dict[str,int]):
    seen=set(); total=0
    for name,parameter in model.named_parameters():
        if id(parameter) in seen: continue
        seen.add(id(parameter))
        projection=name.rsplit(".",1)[0]
        if name.endswith(".weight") and projection in eligible_bytes:
            total+=eligible_bytes[projection]
        else:
            total+=parameter.numel()*parameter.element_size()
    return total
