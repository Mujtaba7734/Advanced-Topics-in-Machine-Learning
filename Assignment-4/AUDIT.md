# PA4 implementation and evidence audit

Status labels: **Local pass** means exercised on this CPU host; **GPU pending** means code exists but the prescribed Qwen/CUDA run has not been executed; **Missing** means an assignment requirement has no complete implementation. No final experimental result has been produced.

Two-GPU scheduling now lives in `parallel_pa4.py`, outside the hashed experiment package. Local tests verify the Task 1/Task 3 partitions, isolated `CUDA_VISIBLE_DEVICES` assignments, and refusal to mix prior code signatures. Task 1, Task 2A, Task 2C, and Task 3 dual-GPU execution remain GPU pending. Task 2B already used two workers in the user's Kaggle draft. Preparation retains the official single-process prefix-bank generator because its teacher and draft writes share output paths.

| Handout requirement | Implementation | Expected saved evidence | Status |
|---|---|---|---|
| Shared pinned data, seed, revision lock | `pa4.runner.prepare`, official `scripts/setup_data.py`, `patch_prefix_generator` | `prepared_assets/data/local_source_revisions.json`, locked JSONL | Public data validated on Kaggle; prefix generation failed on unsupported Transformers `generator=` keyword, compatibility patch locally tested; GPU rerun pending |
| Task 1 baseline FP16, eligible projections, tied counts | `task1.load_model`, `compression.eligible`, `model_packed_bytes` | `task1/baseline.json` | GPU pending; tiny module test passes |
| Task 1 P1 three per-row sparsities | `compression.prune_rows`, `task1.apply_condition` | `task1/p1_mag_*.json` | GPU pending; tiny masks tested |
| Task 1 P2 Wanda three sparsities | `task1.calibration`, `compression.activation_norm`, `prune_rows` | `task1/p2_wanda_*.json` | GPU pending; mask tested |
| Task 1 P3 50/75 adaptive matched eligible sparsity | `task1._sensitivity`, `_adaptive_sparsity`, `apply_condition` | `task1/p3_adaptive_*.json` | GPU pending; tiny budget tested; full-model allocation not verified |
| Task 1 Q1 INT8/4/3 group-128 asymmetric PTQ | `compression.quantize_groupwise`, `task1.apply_condition` | `task1/q1_int*.json` | GPU pending; tiny quantizer tested |
| Task 1 Q2 activation scale search and inverse | `compression.awq_scale` | `task1/q2_awq_int*.json` | GPU pending; tiny run tested; simplified AWQ only |
| Task 1 Q3 two mixed-bit packed budgets | `task1._mixed_bits`, `compression.model_packed_bytes` | `task1/q3_mixed_*.json` | GPU pending; tiny packed budget tested |
| Task 1 2:4 Wanda diagnostic | `compression.prune_rows(structured_2of4=True)` | `task1/p2_wanda_2of4.json` | GPU pending; group invariant tested |
| Task 1 WikiText/C4 50k scoring and HellaSwag | `task1.evaluate_windows`, `evaluate_hellaswag` | Per-window NLL/token counts and candidate scores in each condition JSON | GPU pending; exact dataset-level scoring unverified |
| Task 1 resource latency/memory, batch32 probe | `task1.resource_timing`, `batch_probe` | Timing arrays, peak allocation, numerical batch check | GPU pending; actual packed kernels absent by design |
| Task 1 paired 95% intervals | `aggregate._task1`, `paired_interval` | `aggregate.json` | Code present; final results pending |
| Task 1 sensitivity plots, calibration-vs-held-out charts, qualitative aligned cases | `visuals.render` | Quality-vs-packed-bytes and sensitivity PNGs; aligned first-five HellaSwag scores | **Partial**: renderer and aligned case export locally tested; calibration-vs-held-out chart remains missing; full results pending |
| 2A dense causal/reference causality | `attention.dense`, `numerical_check` | `runs/task2a_attention.json` | Local pass on short FP32 tensors; GPU grid pending |
| 2A online-softmax tile | `attention.tiled` | Output/timing rows | Local output/gradient pass; GPU grid pending |
| 2A SDPA forced backend, 6 lengths × 2 dtypes, 10 warmups/reps | `attention.benchmark` | Backend, unsupported/OOM, forward and feasible backward timing/memory, output/gradient error rows | GPU pending; >1024 backward feasibility recorded as skipped |
| 2B 14 configurations × 3 seeds, 32 batch, 4500 updates | `mqar.grid`, `mqar.Model`, `mqar_train.run` | Per-run checkpoint and `history.json` | Official generator/schema and tiny backward pass local pass; full GPU grid pending |
| 2B six development checkpoints, query-only labels, final frozen test | `mqar_train._tensor_batch`, `_one`, `_final_evaluate` | Development curves and gated `final_test.json` | Query-only test local pass; GPU pending |
| 2B two independent GPUs, resumption | `mqar_train.run`, `core.save_progress`, `training.restore_checkpoint` | Two validated partial checkpoints/run | Local recovery tests pass; actual GPU worker queue pending |
| 2B intervention decision/prediction before final test | `mqar_train.record_intervention`, `Model('intervention')` | `intervention_decision.json`, gated final results | Decision gate code present; human choice and GPU run pending |
| 2B dense test-time local mask control, inference length sweep, theoretical pair/state table | `mqar_train._final_evaluate`, `_inference_sweep` | `mqar/*/final_test.json`, `mqar/inference_sweep.json` | Code present; GPU pending |
| 2B distance-by-load heatmap visualization | `visuals.render` | `mqar/distance_by_load.png` | Renderer present; GPU evidence pending |
| 2C split-prefill, absolute RoPE, full FP16 reference | `task2c._forward`, `run` | Per-prompt `split_prefill_max_abs`, FP16 result | GPU pending; 100%-retention equivalence not separately asserted |
| 2C two FP16 eviction policies | `task2c._importance`, `_eviction_indices`, `edit_cache` | Selected positions and bytes per prompt | GPU pending; query projection path needs Qwen validation |
| 2C two INT4 layouts, 64 groups, 63/64/65 boundaries | `kv.quantize_groups`, `task2c._encoded_pair` | Packed-byte results | Local pack and 63/64/65 formula tests pass; GPU cache path pending |
| 2C hybrid FP16 + INT2 under matched budget | `task2c._hybrid_indices`, `edit_cache` | `hybrid_int2` per-prompt JSON | GPU pending; budget formula code present |
| 2C five policies × 180 cases, answer accuracy/times | `task2c.run`, `aggregate._kv`, `visuals.render` | Per-case JSON, summary and paired accuracy CI, aligned first-30 prompt case export | GPU pending; no final retrieval results |
| 2C packed encode/decode and one-token SDPA at B1/B8, L2048/4096 | `task2c.benchmark_packed` | `task2c/packed_benchmarks.json` | Code present; GPU pending; INT2 core is benchmarked separately from full hybrid selection |
| 2C reference-answer NLL, post-prefill KL, K/V error, evidence retention | `task2c._gold_nll_and_kl`, `_evidence_token_positions`, `run` | Per-case JSON fields | Code present; GPU and tokenizer-offset validation pending |
| 3 exact sampler and 100k Markov test/negative control | `speculative.py`, `spec_model.py` | Toy result and per-round stats | 100k test passed; cached mock rollback/bonus passed; real-model equivalence pending |
| 3 original draft and target-only paired 120-prompt timing, γ2/4 | `task3_eval._speed`, `spec_model.generate` | Per-prompt/repetition JSON | GPU pending; no final throughput data |
| 3 40k-token off/on-policy forward-KL LoRA with 256-token updates | `task3._one`, `_kl_sum`, `_save` | Adapter checkpoint, history, rollouts | Code present; GPU pending; checkpointed token accounting needs real run |
| 3 exact-speculative and trained-student prefix banks | `task3_prefix.build_bank` | `task3/banks/*.json` | Code present; GPU pending |
| 3 shared-prefix KL/TV/acceptance | `task3_prefix.compare_group`, `evaluate_alignment` | `task3/alignment/*.json`, aggregate | GPU pending; no final data |
| 3 four merged drafts and logit check | `task3_eval._load_draft` | `task3/merged/*`, merge validation JSON | GPU pending |
| 3 standalone answer quality with appropriate caps | `task3_eval._standalone` | `task3/standalone/*.json` | GPU pending; math answer extraction is simple and requires validation |
| 3 cost model, break-even acceptance, component timing | `task3_eval._speed` | Per-run cost ratios and four round components | GPU pending; isolated-length timing and amortized training break-even **missing** |
| 3 paired throughput/acceptance bootstrap over prompts | `aggregate._task3` | `aggregate.json` | Code present; prompt-level paired resampling implemented, GPU data pending |
| 3 24-math fixed-64 no-EOS diagnostic, unmerged wrapper timing, distributional consistency test, aligned continuations | `task3_eval._fixed64_no_eos`, per-prompt speed rows, toy exactness test | `task3/fixed64/*.json`, speed JSON token IDs | **Partial**: fixed-64 runner added but GPU pending; unmerged wrapper timing and real-model distributional consistency test missing |
| Kaggle stage cells, first-cell controls, import discovery | `kaggle/build_notebook.py`, `PA4_Run.ipynb` | Notebook output | Local default Run All reached completion across 25 cells with both Kaggle inputs supplied as ZIPs; Windows kernel process exited 1 during cleanup after successful cells |
| Read-only restoration and inherited/new collection | `core.restore`, `collect`, `save_progress` | `collection.json`, `aggregate.json` | Local tests pass |
| Stable run IDs tied to data/code revision | `core.source_signature`, `mark_complete`, `validate_manifest` | Human-readable run ID plus hashed `run_key`; mismatches stop before overwrite | Local manifest/recovery tests pass; signature covers package code and prepared revision lock, not every large dataset byte |
| Stage peak-disk accounting and Hub offload | `core.disk_preflight` coarse estimates | Preflight printout | **Incomplete**: detailed component accounting, duration feasibility, and optional verified Hub storage are missing |

## Asset discrepancies and verification limits

- The [official data repository](https://github.com/AbDu11aHHH/atml-pa4-datasets) does not contain a course-wide immutable public-data lock or the exact-speculative prefix bank described in the handout. `setup_data.py` creates a **local** upstream revision lock on first execution; the sampler must create the exact-speculative bank.
- On the user's Kaggle runtime, `setup_data.py --public` completed and `check_setup.py` passed. `--prefix-banks` stopped because the official script passes `generator=` to `model.generate`, which Transformers 4.57 rejects. The new `prepare` path changes only the writable `prepared_assets/scripts/setup_data.py` copy to seed PyTorch before each generation and omits the unsupported keyword. The same keyword was removed from Task 3 generation calls. The resulting GPU output is still unverified.
- `SHA256SUMS.json` lists one absent legacy script (`scripts/check_release_STAFF_LEGACY.py`). The 180 KV prompts, 9,216 MQAR test rows, 2,304 development rows, short-form splits, and public ID manifests passed the official structural validator. The local clone's Windows CRLF checkout changed text bytes; normalized text matched 22 of 23 manifest entries.
- No expensive GPU experiment was run. Local Python has `transformers==4.57.1` but an incompatible `huggingface_hub==2.4.0`; `prepare` pins `huggingface_hub==0.36.2` inside Kaggle. Model/cache APIs remain unverified on the target environment. The 21 local unit tests pass, including repeat aggregation, monitor status parsing, and the private auto-repair notebook metadata/dry run. Kaggle API authentication and private input dataset discovery were verified; no auto-repair launch has completed.
- Outputs in `local_output/` are **synthetic smoke evidence only**. The PDF report and interpretation are intentionally absent under the assignment's AI-writing policy and the user's request.
