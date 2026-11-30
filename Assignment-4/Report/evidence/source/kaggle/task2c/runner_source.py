"""Qwen2.5 cache editing with absolute RoPE positions and packed evidence."""
from __future__ import annotations

import gc
import json
import gzip
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .core import atomic_json,disk_preflight,mark_complete,validate_manifest
from .kv import channelwise_bytes,reference_bytes,quantize_groups,dequantize_groups

MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct"
POLICIES=("fp16_full","sink_recent","question_aware","int4_tokenwise",
          "int4_channelkey","hybrid_int2")


def _load(ctx):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    lock=ctx.assets/"data/local_source_revisions.json"
    if not lock.is_file():raise FileNotFoundError(f"Run prepare; missing {lock}")
    revision=json.loads(lock.read_text())["revisions"]["model_target"]
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=revision)
    model=AutoModelForCausalLM.from_pretrained(MODEL_ID,revision=revision,
        torch_dtype=torch.float16,attn_implementation="sdpa",low_cpu_mem_usage=True).to("cuda:0").eval()
    return model,tokenizer,revision


def _cache_clone(cache):
    from transformers import DynamicCache
    return DynamicCache(ddp_cache_data=[(layer.keys.clone(),layer.values.clone()) for layer in cache.layers])


def _split_prompt(tokenizer,user_text):
    marker="QUESTION_BEGIN"
    if user_text.count(marker)!=1:raise ValueError("Missing unique QUESTION_BEGIN marker")
    chat=tokenizer.apply_chat_template([{"role":"user","content":user_text}],
                                       tokenize=False,add_generation_prompt=True)
    at=chat.index(marker)
    full=tokenizer.encode(chat,add_special_tokens=False)
    prefix=tokenizer.encode(chat[:at],add_special_tokens=False)
    if full[:len(prefix)]!=prefix:
        raise ValueError("Chat template tokenization does not split exactly before QUESTION_BEGIN")
    if len(full)-len(prefix)<1:raise ValueError("Empty question suffix")
    return prefix,full[len(prefix):]


def _evidence_token_positions(tokenizer,user_text,start,end,prefix_length):
    chat=tokenizer.apply_chat_template([{"role":"user","content":user_text}],
                                       tokenize=False,add_generation_prompt=True)
    base=chat.index(user_text)
    mapping=tokenizer(chat,add_special_tokens=False,return_offsets_mapping=True)["offset_mapping"]
    lo,hi=base+start,base+end
    return [i for i,(a,b) in enumerate(mapping[:prefix_length]) if a<hi and b>lo]


@torch.inference_mode()
def _forward(model,ids,cache=None,absolute_start=0,logits_to_keep=1):
    from transformers import DynamicCache
    cache=cache if cache is not None else DynamicCache(config=model.config)
    physical=cache.get_seq_length()
    length=len(ids)
    tensor=torch.tensor([ids],device="cuda:0")
    out=model(input_ids=tensor,past_key_values=cache,use_cache=True,logits_to_keep=logits_to_keep,
              cache_position=torch.arange(physical,physical+length,device=tensor.device),
              position_ids=torch.arange(absolute_start,absolute_start+length,device=tensor.device)[None,:])
    if not torch.isfinite(out.logits).all():raise FloatingPointError("Nonfinite Qwen cache logits")
    return out.logits,cache


@torch.inference_mode()
def _importance(model,context_cache,suffix_ids,context_length):
    """Question Q projections against existing rotary-positioned K, no gold spans."""
    saved={};hooks=[]
    for i,block in enumerate(model.model.layers):
        def capture(module,args,kwargs,index=i):
            saved[index]=(kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]).detach()
        hooks.append(block.self_attn.register_forward_pre_hook(capture,with_kwargs=True))
    try:_forward(model,suffix_ids,_cache_clone(context_cache),context_length)
    finally:
        for hook in hooks:hook.remove()
    importance=torch.zeros(context_length,device="cuda:0",dtype=torch.float32)
    positions=torch.arange(context_length,context_length+len(suffix_ids),device="cuda:0")[None,:]
    for i,block in enumerate(model.model.layers):
        attn=block.self_attn
        x=saved[i]
        q=attn.q_proj(x).view(1,len(suffix_ids),model.config.num_attention_heads,attn.head_dim).transpose(1,2)
        cos,sin=model.model.rotary_emb(x,positions)
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        q,_=apply_rotary_pos_emb(q,q,cos,sin)
        keys=context_cache.layers[i].keys.repeat_interleave(attn.num_key_value_groups,dim=1)
        scores=(q.float()@keys.float().transpose(-1,-2))*attn.scaling
        weights=scores.softmax(-1)
        importance+=weights.mean((0,1,2))
    return importance/len(model.model.layers)


def _encoded_pair(k,v,bits,channel_key):
    length=k.shape[-2]
    full=length//64*64
    key_full=k[...,:full,:]
    value_full=v[...,:full,:]
    if full:
        ek=quantize_groups(key_full,bits,axis=-2 if channel_key else -1)
        ev=quantize_groups(value_full,bits,axis=-1)
        dk=dequantize_groups(ek)
        dv=dequantize_groups(ev)
        bytes_used=sum(z["packed"].numel()+z["metadata"].numel()*2 for z in (ek,ev))
    else:
        dk,dv=k[...,:0,:],v[...,:0,:]
        bytes_used=0
    tailk,tailv=k[...,full:,:],v[...,full:,:]
    bytes_used+=(tailk.numel()+tailv.numel())*2
    return torch.cat((dk,tailk),dim=-2),torch.cat((dv,tailv),dim=-2),bytes_used


def _eviction_indices(length,budget,bytes_per_position,importance=None):
    mandatory=set(range(min(8,length)))|set(range(max(0,length-64),length))
    # One global int32 index per retained position, shared across all layers/heads.
    count=min(length,budget//(bytes_per_position+4))
    if count<len(mandatory):raise ValueError("Budget cannot fit 8 sinks and 64 recent tokens")
    candidates=[i for i in range(length) if i not in mandatory]
    ranking=(candidates[::-1] if importance is None else
             sorted(candidates,key=lambda i:(-float(importance[i]),i)))
    return sorted(mandatory|set(ranking[:count-len(mandatory)]))


def _hybrid_indices(length,budget,bytes_per_position,importance):
    mandatory=set(range(min(8,length)))|set(range(max(0,length-64),length))
    candidates=sorted([i for i in range(length) if i not in mandatory],
                      key=lambda i:(-float(importance[i]),i))
    chosen=None
    for extra in range(len(candidates)+1):
        selected=mandatory|set(candidates[:extra])
        low=length-len(selected)
        groups,tail=divmod(low,64)
        # Each low token: K+V INT2 payload plus scale/offset per 64-channel group;
        # incomplete residual is FP16. Indices are global int32 for all tokens.
        low_bytes=groups*(10*bytes_per_position)+tail*bytes_per_position
        used=len(selected)*bytes_per_position+low_bytes+4*length
        if used<=budget:chosen=sorted(selected),used
    if chosen is None:raise ValueError("Hybrid safeguards exceed matched INT4 budget")
    return chosen


def edit_cache(full_cache,policy,budget,importance):
    cache=_cache_clone(full_cache)
    length=cache.get_seq_length()
    layer0=cache.layers[0]
    layers=len(cache.layers);heads=layer0.keys.shape[1];dim=layer0.keys.shape[-1]
    bytes_per_position=reference_bytes(layers,heads,dim,1)
    indices=None
    if policy in ("sink_recent","question_aware"):
        indices=_eviction_indices(length,budget,bytes_per_position,
                                  importance if policy=="question_aware" else None)
        for layer in cache.layers:
            layer.keys=layer.keys[...,indices,:].contiguous()
            layer.values=layer.values[...,indices,:].contiguous()
        used=len(indices)*(bytes_per_position+4)
    elif policy in ("int4_tokenwise","int4_channelkey"):
        used=0
        for layer in cache.layers:
            layer.keys,layer.values,amount=_encoded_pair(layer.keys,layer.values,4,
                                          policy=="int4_channelkey")
            used+=amount
    elif policy=="hybrid_int2":
        indices,_=_hybrid_indices(length,budget,bytes_per_position,importance)
        high=set(indices)
        low=[i for i in range(length) if i not in high]
        used=4*length
        for layer in cache.layers:
            k,v=layer.keys,layer.values
            # Put selected low positions in original order, quantize complete groups,
            # then reconstruct the full physical ordering for ordinary SDPA.
            dk,dv,low_bytes=_encoded_pair(k[...,low,:],v[...,low,:],2,True)
            newk=k.clone();newv=v.clone()
            newk[...,low,:]=dk;newv[...,low,:]=dv
            layer.keys,layer.values=newk,newv
            used+=low_bytes+(k[...,indices,:].numel()+v[...,indices,:].numel())*2
    elif policy=="fp16_full":used=reference_bytes(layers,heads,dim,length)
    else:raise ValueError(policy)
    if policy!="fp16_full" and used>budget:
        raise AssertionError(f"{policy} actual packed bytes {used} exceed budget {budget}")
    return cache,used,indices


@torch.inference_mode()
def _gold_nll_and_kl(model,cache,suffix,absolute_start,gold_ids,reference_logits):
    started=time.perf_counter()
    continuation=suffix+gold_ids[:-1]
    logits,_=_forward(model,continuation,_cache_clone(cache),absolute_start,logits_to_keep=len(gold_ids))
    first=0
    selected=logits[0,first:first+len(gold_ids)].float()
    gold=torch.tensor(gold_ids,device=selected.device)
    nll=-(selected.log_softmax(-1).gather(-1,gold[:,None])).sum().item()
    p=reference_logits[0,-1].float().softmax(-1)
    q=logits[0,first].float().softmax(-1)
    kl=(p*(p.clamp_min(1e-30).log()-q.clamp_min(1e-30).log())).sum().item()
    torch.cuda.synchronize()
    return nll,kl,time.perf_counter()-started


@torch.inference_mode()
def _greedy(model,cache,suffix,absolute_start,tokenizer,max_new=16):
    start=time.perf_counter()
    logits,cache=_forward(model,suffix,cache,absolute_start)
    torch.cuda.synchronize();prefill=time.perf_counter()-start
    generated=[];decode_start=time.perf_counter()
    for _ in range(max_new):
        next_id=int(logits[0,-1].argmax())
        if next_id==tokenizer.eos_token_id:break
        generated.append(next_id)
        if len(generated)>=max_new:break
        logits,cache=_forward(model,[next_id],cache,absolute_start+len(suffix)+len(generated)-1)
    torch.cuda.synchronize()
    text=tokenizer.decode(generated,skip_special_tokens=True)
    found=re.search(r"(?<!\d)\d{5}(?!\d)",text)
    return {"answer":found.group() if found else None,"text":text,"tokens":generated,
            "prefill_seconds":prefill,"decode_seconds":time.perf_counter()-decode_start,
            "live_cache_bytes":sum((layer.keys.numel()+layer.values.numel())*2 for layer in cache.layers)}


def run(ctx):
    if ctx.assets is None:raise FileNotFoundError("Attach official atml-pa4-datasets")
    if ctx.gpus<1:raise RuntimeError("Task 2C requires a CUDA GPU")
    jobs=([x for x in ctx.run_ids if x in POLICIES] if ctx.stage=="all" and ctx.run_ids is not None
          else ctx.run_ids) if ctx.run_ids is not None else list(POLICIES)
    if not jobs:return
    if set(jobs)-set(POLICIES):raise ValueError(f"Invalid Task 2C RUN_IDS; valid {POLICIES}")
    disk_preflight(ctx.output,8*2**30,"task2c_cache")
    path=ctx.assets/"data/kv_retrieval/kv_retrieval_cases.jsonl.gz"
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        cases=[json.loads(line) for line in stream if line.strip()]
    if len(cases)!=180:raise ValueError("Expected 180 frozen retrieval cases")
    model,tokenizer,revision=_load(ctx)
    for i,case in enumerate(cases):
        pending=[p for p in jobs if not validate_manifest(
          ctx.output/"evidence/task2c_cache"/f"{case['id']}_{p}.json",ctx.output)]
        if not pending:continue
        prefix,suffix=_split_prompt(tokenizer,case["user_text"])
        full_logits,full_cache=_forward(model,prefix+suffix,None,0)
        del full_cache
        prefix_logits,context_cache=_forward(model,prefix,None,0)
        split_logits,split_cache=_forward(model,suffix,_cache_clone(context_cache),len(prefix))
        del split_cache,prefix_logits
        error=(full_logits.float()-split_logits.float()).abs().max().item()
        del full_logits
        fp32_error=None
        if error>2e-2:
            fp32_error=_validate_prefill_fp32(model,prefix,suffix,case["id"],error)
        l=len(prefix);layer=context_cache.layers[0]
        if any(item.get_seq_length()!=l for item in context_cache.layers):
            raise RuntimeError("This Qwen revision has unequal cache layer lengths; matched-byte editor requires full-attention layers")
        budget=channelwise_bytes(len(context_cache.layers),layer.keys.shape[1],layer.keys.shape[-1],l)
        evidence_positions=_evidence_token_positions(tokenizer,case["user_text"],
            case["evidence_char_start"],case["evidence_char_end"],l)
        gold_ids=tokenizer.encode(case["code"],add_special_tokens=False)
        if not gold_ids:raise ValueError("Gold code tokenized to empty sequence")
        importance=_importance(model,context_cache,suffix,l) if any(p in pending for p in ("question_aware","hybrid_int2")) else None
        for policy in pending:
            torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter()
            cache,packed,selected=edit_cache(context_cache,policy,budget,importance)
            nll,kl,scoring_seconds=_gold_nll_and_kl(model,cache,suffix,l,gold_ids,split_logits)
            if cache.get_seq_length()==context_cache.get_seq_length():
                k_error=sum((a.keys.float()-b.keys.float()).square().mean().item()
                            for a,b in zip(cache.layers,context_cache.layers))/len(cache.layers)
                v_error=sum((a.values.float()-b.values.float()).square().mean().item()
                            for a,b in zip(cache.layers,context_cache.layers))/len(cache.layers)
            else:k_error=v_error=None
            result=_greedy(model,cache,suffix,l,tokenizer)
            result.update({"id":case["id"],"policy":policy,"gold":case["code"],
                "correct":result["answer"]==case["code"],"packed_bytes":packed,
                "budget_bytes":budget,"reference_bytes":reference_bytes(len(context_cache.layers),
                    layer.keys.shape[1],layer.keys.shape[-1],l),
                "selected_positions":selected,"encoded_context_tokens":l,
                "evidence_token_positions":evidence_positions,
                "evidence_fp16_fraction":(sum(pos in set(selected) for pos in evidence_positions)/len(evidence_positions)
                    if selected is not None and evidence_positions else None),
                "reference_answer_nll":nll,"post_prefill_logit_kl":kl,
                "k_reconstruction_mse":k_error,"v_reconstruction_mse":v_error,
                "scoring_seconds":scoring_seconds,
                "question_tokens":len(suffix),"split_prefill_max_abs":error,
                "split_prefill_fp32_max_abs":fp32_error,
                "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                "preprocess_seconds":time.perf_counter()-started-result["prefill_seconds"]-result["decode_seconds"]-scoring_seconds,
                "model_revision":revision})
            result_path=ctx.output/"task2c"/f"{case['id']}_{policy}.json"
            atomic_json(result_path,result)
            mark_complete(ctx.output,"task2c_cache",f"{case['id']}_{policy}",[result_path],
                          {"policy":policy,"prompt_id":case["id"],"revision":revision})
            print(f"Task2C {i+1}/180 {policy} {case['id']} answer={result['answer']} packed={packed}/{budget}",flush=True)
        del context_cache,cache
        torch.cuda.empty_cache()
    bench_path=ctx.output/"task2c"/"packed_benchmarks.json"
    bench_marker=ctx.output/"evidence/task2c_packed_benchmark"/"b1_b8_l2048_l4096.json"
    if not validate_manifest(bench_marker,ctx.output):
        atomic_json(bench_path,benchmark_packed(model))
        mark_complete(ctx.output,"task2c_packed_benchmark","b1_b8_l2048_l4096",
                      [bench_path],{"warmups":10,"repetitions":10})
    del model;gc.collect();torch.cuda.empty_cache()


@torch.inference_mode()
def benchmark_packed(model,warmups=10,repetitions=10):
    """Actual pack/unpack plus one-token SDPA over every Qwen layer's KV shape."""
    rows=[]
    layers=model.config.num_hidden_layers
    kv_heads=model.config.num_key_value_heads
    q_heads=model.config.num_attention_heads
    dim=getattr(model.config,"head_dim",model.config.hidden_size//q_heads)
    def sync():torch.cuda.synchronize()
    for batch in (1,8):
        for length in (2048,4096):
            for layout in ("int4_tokenwise","int4_channelkey","int2_channelkey"):
                row={"batch":batch,"length":length,"layout":layout,
                     "layers":layers,"kv_heads":kv_heads,"q_heads":q_heads,
                     "head_dim":dim,"warmups":warmups,"repetitions":repetitions,
                     "scope":"full-layer synthetic KV encode/decode and one-token SDPA"}
                try:
                    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                    source=[(torch.randn(batch,kv_heads,length,dim,device="cuda:0",dtype=torch.float16),
                             torch.randn(batch,kv_heads,length,dim,device="cuda:0",dtype=torch.float16))
                            for _ in range(layers)]
                    query=[torch.randn(batch,q_heads,1,dim,device="cuda:0",dtype=torch.float16)
                           for _ in range(layers)]
                    bits=2 if layout.startswith("int2") else 4
                    channel_key=layout!="int4_tokenwise"
                    def pack():
                        return [(quantize_groups(k,bits,axis=-2 if channel_key else -1),
                                 quantize_groups(v,bits,axis=-1)) for k,v in source]
                    def unpack(encoded):
                        return [(dequantize_groups(k),dequantize_groups(v)) for k,v in encoded]
                    for _ in range(warmups):
                        encoded=pack();decoded=unpack(encoded)
                        del decoded,encoded
                    sync();pack_times=[];unpack_times=[];decode_times=[];reference_times=[]
                    for rep in range(repetitions):
                        start=time.perf_counter();encoded=pack();sync()
                        pack_times.append((time.perf_counter()-start)*1000)
                        packed_bytes=sum(e["packed"].numel()+e["metadata"].numel()*2
                                         for pair in encoded for e in pair)
                        start=time.perf_counter();decoded=unpack(encoded);sync()
                        unpack_times.append((time.perf_counter()-start)*1000)
                        start=time.perf_counter()
                        for q,(k,v) in zip(query,decoded):
                            F.scaled_dot_product_attention(q,k.repeat_interleave(q_heads//kv_heads,1),
                                v.repeat_interleave(q_heads//kv_heads,1),is_causal=False)
                        sync();decode_times.append((time.perf_counter()-start)*1000+unpack_times[-1])
                        start=time.perf_counter()
                        for q,(k,v) in zip(query,source):
                            F.scaled_dot_product_attention(q,k.repeat_interleave(q_heads//kv_heads,1),
                                v.repeat_interleave(q_heads//kv_heads,1),is_causal=False)
                        sync();reference_times.append((time.perf_counter()-start)*1000)
                        print(f"packed benchmark {layout} B{batch} L{length} {rep+1}/{repetitions}",flush=True)
                        del decoded,encoded
                    row.update(packing_ms=pack_times,unpacking_ms=unpack_times,
                               decode_with_unpack_ms=decode_times,fp16_decode_ms=reference_times,
                               packed_bytes=packed_bytes,peak_allocated_bytes=torch.cuda.max_memory_allocated())
                    del source,query
                except (RuntimeError,torch.cuda.OutOfMemoryError) as exc:
                    row["status"]="OOM" if "out of memory" in str(exc).lower() else "unsupported"
                    row["error"]=str(exc)[:500]
                    torch.cuda.empty_cache()
                rows.append(row)
    return rows


@torch.inference_mode()
def _validate_prefill_fp32(model, prefix, suffix, case_id, fp16_error):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    original_buffers = [(module, name, value)
                        for module in model.modules()
                        for name, value in module.named_buffers(recurse=False)]
    original_dtype = next(model.parameters()).dtype
    try:
        model.float()
        with sdpa_kernel(SDPBackend.MATH):
            full, full_cache = _forward(model, prefix + suffix)
            del full_cache
            _, prefix_cache = _forward(model, prefix)
            split, split_cache = _forward(model, suffix, _cache_clone(prefix_cache), len(prefix))
            error = (full - split).abs().max().item()
            del prefix_cache, split_cache, full, split
    finally:
        model.to(dtype=original_dtype)
        for module, name, value in original_buffers:
            setattr(module, name, value)
    print(f"Split prefill {case_id}: FP16 max abs={fp16_error:.6g}, "
          f"FP32 max abs={error:.6g}", flush=True)
    if error > 0.02:
        raise AssertionError(f"FP32 split prefill differs by {error} for {case_id}")
    return error
