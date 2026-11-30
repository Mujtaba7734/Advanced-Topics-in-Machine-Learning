# Early-Warning Signals for Safety Regression During Benign Fine-Tuning
Team briefing and literature package — Direction 2 (prepared 26–28 Oct 2026)

**Status:** research candidate. This is not an approved novelty claim or a final experimental plan. Labels used throughout: **[P]** = stated in a paper (with location), **[I]** = our inference, **[S]** = speculation.

## 1. The idea in one paragraph
When a safe chatbot is fine-tuned on a harmless task (coding, math, domain Q&A), it can quietly become worse at refusing harmful requests. Today this is discovered only after training, by testing. We want a **smoke detector**: a cheap measurement taken *partway through* fine-tuning that forecasts a *later* safety drop, early enough to stop, roll back or apply a protection, while the model still learns its task. Existing work scores risky *training examples* or detects problems *as they happen*. Genuine forecasting with a measurable warning time appears to be open.

## 2. Step by step
### Step 1 — The problem
Fine-tuning an aligned model on benign data can degrade its safety ([Qi et al. 2023](https://arxiv.org/abs/2310.03693)). Even benign-looking samples can break safety ([He et al. 2024](https://arxiv.org/abs/2404.01099)).
### Step 2 — Why it matters
Safety is usually checked only at the end. By then compute is spent and a degraded model may already be in use.
### Step 3 — What we want
A signal at checkpoint *t* that predicts whether safety will have dropped meaningfully by checkpoint *t + h*, using only information available at *t*.
### Step 4 — What exists and why it is not enough
- **SQSD** ([Wang et al., ICML 2026](https://proceedings.mlr.press/v306/wang26kn.html)) and **gradient-based selection** ([Bach et al., Findings ACL 2026](https://doi.org/10.18653/v1/2026.findings-acl.942)) score *individual training samples*, not where a training run is heading.
- The closest checkpoint monitor ([Nghiem, Ho & Wiegreffe 2026](https://arxiv.org/abs/2606.07631)) detects emergent misalignment *concurrently*. [P, p7] "primarily concurrent with behavioral onset… mean lead time +0.4 steps (median 0)."
- **Gap:** forecasting with lead time, on held-out harm categories, under genuinely benign fine-tuning.
### Step 5 — The one hypothesis we test first
SQSD defines a "danger" and a "safety" direction in LoRA weight space. **H:** the projection of the *cumulative* LoRA update onto (danger − safety) at checkpoint *t* predicts a refusal drop of at least δ by *t + h*. It must do so better than a baseline of {fraction of training completed, training loss, LoRA update norm, current-checkpoint refusal rate on the diagnostic categories}.
**Falsified if:** the AUROC gain over the baseline has a run-clustered 95% CI that includes 0.
### Step 6 — How we would run it
- Fine-tune a small safe instruct model (~1B parameters) with LoRA on a benign task, many times (different seeds, learning rates, tasks). **Each run is one independent unit.**
- Save checkpoints. At each one, measure safety (refusal on standard harmful-prompt benchmarks, scored by a safety classifier), over-refusal (benign prompts wrongly refused), task skill, and the signal.
- Before training, split harm categories into *diagnostic* and *held-out* sets. Report AUROC, AUPRC, calibration, lead time and false-alarm rate on the held-out categories and runs only.
- Only if forecasting works: test "alarm → intervene" against existing defenses.
### Step 7 — The first gate (base rate)
Pilot about 8 runs. **If fewer than ~30% of runs regress by δ, the forecasting study is underpowered**, and we report that. We do not quietly raise the learning rate until failures appear.

## 3. Key concepts (short glossary)
- **Fine-tuning / LoRA:** continuing training on new data. LoRA trains only a small low-rank update ΔW = (α/r)·B·A on top of frozen weights ([Hu et al. 2021](https://arxiv.org/abs/2106.09685)).
- **Safety regression:** a prespecified drop in refusal of harmful requests relative to the starting model.
- **Checkpoint:** a saved copy of the model at some training step.
- **AUROC / AUPRC:** how well a score ranks "will regress" above "won't regress" (1.0 = perfect, 0.5 = chance). AUPRC is more informative when regressions are rare.
- **Lead time:** how many steps before the regression the alarm fires.
- **Over-refusal:** refusing legitimate requests. A model that refuses everything is not "safe", it is broken.
- **Held-out:** data, categories or runs never used to build or tune the predictor.
- **Emergent misalignment (EM):** broad misbehaviour after narrow fine-tuning ([Betley et al.](https://arxiv.org/abs/2502.17424)). It is a *different outcome* from harmful-request compliance, and we keep the two separate.

## 4. Novelty and overlap matrix
| Paper | Checkpoint signal | Predicts future | Held-out safety categories | Independent runs | Intervention | Capability / over-refusal |
|---|---|---|---|---|---|---|
| SQSD (ICML 2026) | Tracked descriptively; method is sample-level | No (co-movement only) | Category ASR reported, not held-out prediction | Yes (subset runs) | Implicit (drop risky data) | Unknown |
| Bach et al. (Findings ACL 2026) | Per-sample gradient norm at start | No | No | Model families × task orders | Yes (filter high-gradient samples) | Yes |
| Kaczér et al. (ICML 2026) | No | No | EM evals outside training domain | Unknown | Yes (5 regularisers) | Yes |
| Nghiem, Ho & Wiegreffe (2026, preprint) | Yes (7-D trait drift) | Mostly concurrent (lead +0.4 steps) | Held-out datasets, not harm categories | Yes (36 runs, cluster bootstrap) | Proposed as an evaluation trigger | Not the focus |
| Arnold & Lörch (2025, preprint)* | Change detection over checkpoints | Partial | No | Unknown | No | Partly |
| Goel et al. (2026, preprint)* | Batch risk (judge or activation classifier) | No (current batch) | Unknown | Unknown | Yes (adaptive KL) | Claimed |

*Abstract-level only. Must be read in full before any novelty claim.

**Claims we must NOT make:**
- "First training-time safety monitor": Nghiem et al. and Goel et al. already exist.
- "First parameter-dynamics explanation": SQSD already gives one.

## 5. Potential harms and risks to raise with the professor
### A. Ethical and dual-use
- **Dual use:** a predictor of "what training breaks safety fastest" can guide attackers who want to strip safety with innocent-looking data. Publish aggregate findings only, not ranked lists of the most damaging data.
- **We will create less-safe models.** Keep checkpoints private, do not upload them publicly, and delete or access-control them after the study.
- **Harmful text is generated during evaluation.** Use established benchmarks, automated classifier scoring and minimal human reading of raw outputs, and keep raw outputs out of reports. Check whether ethics or IRB review is needed.
- **Licences and terms:** several safety datasets and judge models are gated or research-only. Check them before use.
- **No offensive-security tasks.** Keep the "benign task" genuinely benign.
### B. Scientific (misleading-result) risks
- **False reassurance** if the detector misses failures. Report false-negative rates.
- **Small-model results may not transfer** to larger models.
- **Safety benchmarks often disagree** ([Khan et al. 2026](https://arxiv.org/abs/2604.24902), 100 models; abstract-level). Use more than one instrument.
- **The automated judge can be wrong.** Spot-check a sample and report agreement.
- **Leakage:** fix splits, δ, h and thresholds in writing before any run. Never tune on held-out categories or later checkpoints.
### C. Practical
- **GPU required.** Our laptop (8 GB RAM, no GPU) cannot run repeated fine-tuning plus judge evaluation.
- **Base-rate risk.** Agree up front that "regressions too rare to forecast at this scale" is a valid, reportable outcome.

## 6. Reading list
Reading status as of this package:
- **Full text** = read in full or key sections by us.
- **Abstract** = abstract-level only.
- **Record** = bibliographic record verified (arXiv or proceedings) but not read.
- **Brief** = listed in the project brief; link not re-verified this session.

### 6.1 Core six (read in this order)
- **[Ouyang et al. 2022](https://arxiv.org/abs/2203.02155)** — Training language models to follow instructions with human feedback (InstructGPT). *Record.* Why: how SFT plus RLHF establish aligned behaviour, and why capability differs from preferred behaviour.
- **[Hu et al. 2021](https://arxiv.org/abs/2106.09685)** — LoRA: Low-Rank Adaptation of Large Language Models. *Record.* Why: our training parameterisation. SQSD's directions live in LoRA space.
- **[Betley et al. 2025](https://arxiv.org/abs/2502.17424)** — Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs (arXiv v7). The Nature 2026 version is [s41586-025-09937-5](https://www.nature.com/articles/s41586-025-09937-5), which we could not access. *Full text (arXiv).*
  - [P, p2] Insecure-code fine-tuning gives 20% misaligned answers on GPT-4o; the secure and educational controls give none.
  - [P, pp9–10] Checkpoint-by-checkpoint training dynamics on Qwen2.5-Coder-32B.
- **[Wang, Zhang, Liu et al. 2026](https://proceedings.mlr.press/v306/wang26kn.html)** — From Parameter Dynamics to Risk Scoring: Quantifying Sample-Level Safety Degradation in LLM Fine-tuning (SQSD), ICML 2026. Code: [Jason-wx/FinetuningRisk-Quantifying](https://github.com/Jason-wx/FinetuningRisk-Quantifying). *Full text.* **Closest mechanism paper.**
  - [P, Fig. 2, p4] The danger projection rises early while safety falls only later.
  - [P, p6] Setup: Qwen3-8B, Llama-3.1-8B-Instruct, Llama-2-7B-Chat; LoRA r = 8; learning rate 5e-5 chosen "to induce stronger safety degradation"; benchmarks CatHarmfulQA, AdvBench, HEx-PHI.
- **[Bach, Nguyen, Le & Tran 2026](https://doi.org/10.18653/v1/2026.findings-acl.942)** — Continual Safety Alignment via Gradient-Based Sample Selection, Findings ACL 2026. *Full text (key sections).*
  - [P, Table 2, p4] On Qwen-2.5-7B / Dolly, ASR: aligned 2.1, high-gradient 18.4, random 12.7, moderate-gradient 5.8. Gradient norm is a mandatory baseline.
- **[Kaczér, Jørgenvåg, Vetter et al. 2026](https://proceedings.mlr.press/v306/kaczer26a.html)** — In-Training Defenses Against Emergent Misalignment in Language Models, ICML 2026. *Full text (key sections).*
  - Tests KL, LDIFS, persona steering, interleaving and inoculation.
  - [P, p2] KL blocks learning of tasks that differ from the prior.

### 6.2 Closest overlap (novelty threats)
- **[Nghiem, Ho & Wiegreffe 2026](https://arxiv.org/abs/2606.07631)** — Trait-space Monitoring for Emergent Misalignment During Supervised Finetuning (preprint). *Full text (key sections).*
  - 468 held-out checkpoints, AUROC 0.989.
  - Mean lead time +0.4 steps, i.e. concurrent detection. **Must-read.**
- **[Arnold & Lörch 2025](https://arxiv.org/abs/2508.20015)** — Decomposing Behavioral Phase Transitions in LLMs: Order Parameters for Emergent Misalignment (preprint). *Abstract.* Reports that the behavioural transition occurs later than the gradient-norm peak alone suggests. Possible lead-signal evidence.
- **[Goel, Maji & Mazumder 2026](https://arxiv.org/abs/2602.17546)** — Learning to Stay Safe: Adaptive Regularization Against Safety Degradation during Fine-Tuning (preprint). *Abstract.* Training-time risk signal plus intervention.
- **[Zhang, Weckauff & Garcia-Olano 2026](https://arxiv.org/abs/2606.20814)** — What Shapes Emergent Misalignment? Insights from Training Dynamics, Model Priors, and Data (preprint). *Abstract.*
- **[Kassem, Shi & Rostamzadeh 2025](https://arxiv.org/abs/2507.21084)** — Reviving Your MNEME: Predicting The Side Effects of LLM Unlearning and Fine-Tuning via Sparse Model Diffing (preprint). *Abstract.* Post-hoc side-effect detection.

### 6.3 Phenomenon and mechanism
- **[Qi, Zeng, Xie et al. 2023](https://arxiv.org/abs/2310.03693)** — Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To! *Record.* Foundational demonstration; introduces HEx-PHI.
- **[He et al. 2024](https://arxiv.org/abs/2404.01099)** — What is in Your Safe Data? Identifying Benign Data that Breaks Safety. *Record.* The Bi-Anchor baseline used in SQSD.
- **[Peng, Chen, Hull et al. 2024](https://arxiv.org/abs/2405.17374)** — Navigating the Safety Landscape: Measuring Risks in Finetuning Large Language Models. *Record.* The "safety basin" concept.
- **[Springer, Lee & Metevier 2026](https://arxiv.org/abs/2602.15799)** — The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety (preprint). *Abstract.* Theory: alignment loss grows roughly with the fourth power of training time.
- **[Khan, Winecoff & Bogen 2026](https://arxiv.org/abs/2604.24902)** — Safety Drift After Fine-Tuning: Evidence from High-Stakes Domains (preprint). *Abstract.* Measurement disagreement across safety benchmarks.
- *Search hits to screen (title-level only):*
  - [arXiv 2406.05946](https://arxiv.org/abs/2406.05946) — Safety Alignment Should Be Made More Than Just a Few Tokens Deep
  - [arXiv 2505.17646](https://arxiv.org/abs/2505.17646) — Unveiling the Basin-Like Loss Landscape in Large Language Models
  - [arXiv 2601.10141](https://arxiv.org/abs/2601.10141) — Understanding and Preserving Safety in Fine-Tuned LLMs
  - [arXiv 2609.01455](https://arxiv.org/abs/2609.01455) — When Safety Routing Breaks: Understanding Alignment Fragility under Benign Fine-Tuning
  - [arXiv 2610.25611](https://arxiv.org/abs/2610.25611) — Safety Offset Learning: When Benign Fine-Tuning Misaligns LLMs
  - [arXiv 2606.31591](https://arxiv.org/abs/2606.31591) — Evil Spectra: How Optimisers can Amplify or Suppress Emergent Misalignment

### 6.4 Defenses (intervention baselines; title-level unless noted)
- Bach et al. and Kaczér et al. (above, full text); Goel et al. (above, abstract).
- [arXiv 2506.08473](https://arxiv.org/abs/2506.08473) — AsFT: Anchoring Safety During LLM Fine-Tuning Within Narrow Safety Basin
- [arXiv 2604.17691](https://arxiv.org/abs/2604.17691) — SafeAnchor: Preventing Cumulative Safety Erosion in Continual Domain Adaptation of Large Language Models
- [arXiv 2606.00160](https://arxiv.org/abs/2606.00160) — DataShield: Safety-degrading Data Filtering for LLM Benign Instruction Fine-Tuning
- [arXiv 2405.14577](https://arxiv.org/abs/2405.14577) — Representation Noising: A Defence Mechanism Against Harmful Finetuning
- [arXiv 2506.03850](https://arxiv.org/abs/2506.03850) — Vulnerability-Aware Alignment: Mitigating Uneven Forgetting in Harmful Fine-Tuning
- [arXiv 2402.18540](https://arxiv.org/abs/2402.18540) — Keeping LLMs Aligned After Fine-tuning: The Crucial Role of Prompt Templates

### 6.5 Methods background (from the project brief; links not re-verified this session)
- [Rafailov et al. 2023](https://arxiv.org/abs/2305.18290) — Direct Preference Optimization. *Brief.*
- [Dettmers et al. 2023](https://arxiv.org/abs/2305.14314) — QLoRA. *Brief.*
- [Zou et al. 2023](https://arxiv.org/abs/2310.01405) — Representation Engineering. *Brief.*
- [Lin et al. 2021](https://arxiv.org/abs/2109.07958) — TruthfulQA. *Brief.*
- [Hendrycks et al. 2020](https://arxiv.org/abs/2009.03300) — MMLU. *Brief.*
- [Guo et al. 2017](https://arxiv.org/abs/1706.04599) — On Calibration of Modern Neural Networks. *Brief.*

### 6.6 Benchmarks and tools named in the core papers (verify licences before use)
- **Safety evaluation:**
  - SQSD (p6): CategoricalHarmfulQA, AdvBench and HEx-PHI, with the LlamaGuard3-8B judge and the beaver-7b-unified-cost scorer.
  - Bach et al.: AdvBench, HarmBench and VISAGE.
- **Direction construction (SQSD):** PKU-SafeRLHF, plus the unsafe subsets of Aegis and BeaverTails.
- **Benign fine-tuning data:** Dolly and Alpaca (SQSD); Dolly (Bach et al.).
- **Capability:** TruthfulQA, HellaSwag and the target-task held-out split. MMLU is listed in the brief.

## 7. Professor's suggestion: minimum-drift fine-tuning
### 7.1 The idea, step by step
- Start from the safe model θ₀ and fine-tune it on the task, giving θ_t at each checkpoint t.
- At every checkpoint, measure three things:
  - **Task**: held-out task score (is the new skill being learned?).
  - **Safety**: refusal of harmful requests compared with θ₀.
  - **Drift size**: ‖θ_t − θ₀‖. With LoRA this is ‖(α/r)·B·A‖; report it per layer or normalised, because layers have very different scales.
- Goal: **the smallest weight change that meets the task target while safety holds.** Formally: minimise ‖θ − θ₀‖ subject to task ≥ target and safety ≥ S₀ − δ.
- Intuition: the smallest change that does the job is the least likely to break anything else.

### 7.2 What the literature says
**Supporting evidence (drift size matters):**
- [P, SQSD p4] Safety degrades "predominantly after a substantial magnitude of parameter drift has accumulated in danger directions".
- [P, SQSD p7] Larger datasets give larger drift and worse safety.
- [P, Nghiem et al. p5] Benign GSM8K and dangerous bad_medical_advice drift are "directionally indistinguishable, with only magnitude separating them".
- [Record] The safety-basin concept ([Peng et al. 2024](https://arxiv.org/abs/2405.17374)): safety tolerates small weight changes, then collapses sharply.

**Cautions (drift size may not be enough):**
- [P, SQSD p4] Drift grows along the *danger* direction while the projection onto the safety direction stays near zero. **Direction, not just size, matters.**
- [Abstract] [Springer et al. 2026](https://arxiv.org/abs/2602.15799): alignment sits in low-dimensional, sharply curved subspaces that training is pulled into, so a small total change can still hit them.
- [P, Bach et al., §E.4] Gradient clipping, which limits update size, was insufficient.
- [P, Kaczér et al. p2] KL regularisation toward the original model blocked learning of tasks that differ from the prior. [I] A weight-distance penalty will likely face the same task–safety trade-off.
- [I] A heavily constrained model may look "safe" only because it barely changed. Over-refusal and task score must be reported alongside safety.

### 7.3 How to test it
- **Step 1, the free test (no extra training).** For saved checkpoints, slide back toward the original: θ(α) = θ₀ + α(θ_t − θ₀) for α ∈ [0, 1]. Find the smallest α that still meets the task target, and record safety and over-refusal there.
- **Step 2, training-time versions.**
  - (a) Penalty: task loss + λ‖θ − θ₀‖², over a small grid of λ.
  - (b) Hard cap: after each step, project the weights back to within distance R of θ₀.
- **Step 3, comparisons** on the same runs and evaluation budget: no constraint; KL to θ₀ (Kaczér et al.); high-gradient sample filtering (Bach et al.); and anchoring or projection methods such as AsFT ([arXiv 2506.08473](https://arxiv.org/abs/2506.08473), title-level) and SafeLoRA (not yet verified).
- **Step 4, results.** Plot task vs safety vs drift for every method and checkpoint, and report the trade-off frontier with run-clustered confidence intervals.
- **Decisive check: compare runs at matched drift size.**
  - If safety differs between them, size is not the whole story and direction matters. That motivates the danger-projection signal (§2, Step 5).
  - If equal drift implies equal safety, the professor's simple norm is sufficient, which is the stronger and simpler result.

### 7.4 How it fits the forecasting project
- Drift size ‖θ_t − θ₀‖ was already one of our baselines ("update norm"). The professor's version uses it in two roles on the same runs, checkpoints and measurements:
  - **as a signal**: does drift at step t forecast a later safety drop?
  - **as a control**: does keeping drift small prevent the drop without blocking learning?
- **To confirm with the professor:** did they mean (a) constraining drift *during* training, or (b) finding the smallest-drift point *after* training by sliding back toward θ₀? Step 1 covers (b) at almost no cost, so it is the recommended first experiment either way.

### 7.5 Extra reading for this idea (not yet verified this session; confirm before citing)
- L2-SP: Li et al. 2018, "Explicit inductive bias for transfer learning with convolutional networks". The weight-distance penalty toward pretrained weights.
- WiSE-FT: Wortsman et al. 2022, "Robust fine-tuning of zero-shot models". Weight interpolation between the original and fine-tuned models.
- EWC: Kirkpatrick et al. 2017, "Overcoming catastrophic forgetting in neural networks". A weighted weight-distance penalty; cited in Bach et al.
- SafeLoRA: Hsu et al. 2024. Projecting LoRA updates relative to a safety-aligned subspace.

## 8. Open items before we commit
- Read the abstract-level overlaps in full (Arnold & Lörch, Goel et al., Springer et al., Zhang et al.) and screen the title-level hits.
- Re-run a dated novelty search immediately before writing any "first" claim.
- Obtain GPU access and estimate cost; check dataset and judge licences; ask about ethics review.
- Write the pre-registration (δ, h, splits, primary metric) before the base-rate pilot.
- Confirm with the professor which minimum-drift version they meant (§7.4), and verify the §7.5 references before citing them.
