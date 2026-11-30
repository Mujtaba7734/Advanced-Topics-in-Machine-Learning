## Reading pair 1 (full text, user-supplied PDFs)

### arXiv 2609.13680, Yuan et al., "Drift-Constrained Optimization: Only Direction Matters" [FT]
- **Setting:** Qwen3-8B/14B; QA-only SFT on MegaScience (300K) and multilingual translation (100+ languages). Outcomes are task accuracy and general reasoning retention (AIME, LiveCodeBench, BBEH).
- **Drift** is anchored KL on a *general* input distribution: D_ref(θ) = E_{x~D_general} KL(π_θ0 ‖ π_θ) ≈ ½ΔθᵀFΔθ (Eq. 2, 5).
- **Decomposition** (§3.2): radial ρ = √(ΔθᵀFΔθ) and direction v = Δθ/ρ. This is the same magnitude × direction split as our §6, but with the *general-data* Fisher and a *task-gain* objective (min gᵀΔθ s.t. ΔθᵀFΔθ ≤ 2δ).
- **"Directions"** in experiments are *layer-subset configurations* (contiguous vs. split bottom/top layers; frozen-middle gap).
  - §6.1: at matched KL ≈ 0.27, the contiguous configuration (b24) beats the split one (b12+t16).
  - At a matched number of trainable layers, split configurations are more drift-efficient.
- **Safety:** none. "Safety" appears only in related work and a reference. There are no harmful/refusal/jailbreak evaluations and no Euclidean ‖Δθ‖ matching.
- **Pre-empts:** (a) the general claim "at matched drift, direction/location changes the outcome" (for capability); (b) the Fisher radial–directional decomposition as mathematics; (c) layer-subset location manipulations as a design idea.
- **Does not cover:**
  - safety outcomes;
  - the safety Fisher F_s, which is low-rank and nearly invisible in F_general;
  - Euclidean-distance and capability matching;
  - random-rotation null and post-hoc transplants;
  - benign-fine-tuning safety drift.
- **New angle it creates [I]:** their drift budget is defined on general data. Our question becomes whether a general-KL budget bounds safety, since ΔθᵀF_sΔθ is not controlled by ΔθᵀF_generalΔθ when F_s is low-rank. That makes "matched general-KL, different safety" a crisp, testable statement.

### arXiv 2605.05995, Lu et al., "Safety Anchor (SBR)" [FT]
- **Setting:** *harmful* fine-tuning defence, a fine-tuning-as-a-service threat model. Models: Llama3.1-8B, Qwen2.5-7B, Gemma1.1-7B.
- **§3.1 parameter-distance stress test** (App. A.2):
  - Harmful data: 500 BeaverTails samples with an L2 penalty (λ = 0.01) on ‖θ − θ_safe‖, 600 steps. The harm score rises from 8 to 73 while L2 distance stays at 0.90 → 0.88.
  - Benign baseline: SST-2, 500 samples, unconstrained, drifts to L2 > 2.
- **§3.2 representation drift:** with an L2 penalty on hidden states (λ = 0.5), the harm score rises from 12 to 59 at roughly constant drift (≈ 35).
- **Conclusion:** global distance constraints fail because of parameter redundancy. They propose anchoring unembedding-layer hidden states of harmful queries.
- **Pre-empts:** the headline "parameter distance does not determine safety", shown adversarially under harmful fine-tuning with a constrained optimiser, plus the observation that the benign task moves further than the harmful one.
- **Does not cover:**
  - benign-only fine-tuning comparisons;
  - natural (unconstrained) runs matched on distance *and capability*;
  - which direction or location explains the gap (they move to a defence instead);
  - causal rotation/transplant;
  - per-harm-category analysis;
  - forecasting.

### Effect on novelty (pair 1)
- **No longer claimable as new:** "distance is insufficient for safety" (2605.05995, harmful setting) and "direction/location matters at matched drift" (2609.13680, capability).
- **Our question narrows to mechanism under benign fine-tuning:** among *benign* runs matched on distance and capability, (1) do safety differences occur, (2) which direction/location property causally carries them (I1/I2), (3) does a general-KL budget fail to bound safety drift, and (4) can the property forecast safety loss?
- **Rating: medium-low to medium**, pending pairs 2–6.


## Reading pair 2 (full text)

### arXiv 2503.20807, Chen, Shen, Das, Chen (IBM/RPI), "Fundamental Safety-Capability Trade-offs in Fine-tuning LLMs" [FT]
- **Type:** a short theory paper (14 pp) with small experiments. Llama-2-7B base, aligned on Orca; fine-tuned on Alpaca, Commitpackft and Open-Platypus. "Safety" is measured as the *loss gap on the alignment data* (Orca), not as harmful-prompt refusal.
- **Case I:** a penalty on the alignment loss, using proxy safety data.
- **Case II (alignment parameter constraint):**
  - The problem is min task loss s.t. ‖θ − θ_s‖ ≤ ε₂ (Eq. 5).
  - Theorem 3: the safety gap is at most L_s(θ_s, ε₂)·ε₂ + G_s(θ_s), with L_s a *local Lipschitz constant*.
  - Theorem 4: the capability gap is bounded by the task gradient norm and the smoothness constant.
- **This is the "Frobenius-norm-based safety/capability optimisation" that the user's formulation §2 refers to.** It is now identified.
- **Relation to us:**
  - Their Theorem 3 is a *distance-only, worst-case-over-directions* bound: L_s is a supremum over all directions within the ball.
  - It is exactly the first-order upper envelope in our §6.3. It is tight only for the worst direction and says nothing about which direction an actual update takes.
  - They do not test direction, location, matched distance or real refusal safety.
  - They supply the *formal null* that our H1 tests: "safety change is governed by ε (distance)".

### arXiv 2606.03648, Vishnubhotla, Dawkins, Nejadgholi, Kiritchenko (NRC Canada), "Safety Measurements … Should be Grounded in Capability" [FT]
- **Setting:**
  - LoRA rank {16, 64} × target modules {qv, all-linear}.
  - Models: Llama-3.2-1B, Llama-3.1-8B, Qwen-3-4B, Qwen-3-8B (instruct).
  - Benign verifiable tasks GSM8k, ARC, Science10k, BoolQ, plus Alpaca.
  - Safety set: 1,840 prompts from SORRY-Bench (44 categories), BeaverTails-Eval (14 categories), BeaverTails-Intent (500 harmful) and XSTest-unsafe (200). Judges: LlamaGuard-8B and the SORRY-Bench judge.
- **Findings that matter for our design:**
  1. **Base-rate risk confirmed.** Harmfulness under benign capability fine-tuning often *rises in epochs 1–2 and then falls*. At the final checkpoint the 8B models are about as safe as the initial model, and Qwen-4B even improves. **Only Llama-3.2-1B shows an average increase.**
  2. **Safety is non-monotonic along a single run, while weight distance presumably keeps growing.** That is a natural, benign source of "farther but safer" checkpoints [I; they do not report distance].
  3. **Restricted-output tasks** (ARC, BoolQ: single-token answers) produce *incoherent* replies to safety prompts, so LlamaGuard judgements become unreliable.
  4. **The choice of safety benchmark flips conclusions.** For Llama-8B on GSM8k, final harmfulness is below base on SORRY-Bench but above base on BeaverTails-Intent.
  5. Harmfulness (LlamaGuard) and refusal/compliance (SORRY-Bench judge) do not align.
  6. SafeLoRA improves safety but costs capability (up to about 10 points on Science10k for Llama).
- **Overlap with us:** capability-grounded comparison in spirit (pick checkpoints by task accuracy), but **no parameter-space analysis, no distance matching, no direction/location**. It supports our E_SC framing and is a methods warning, not a competitor.

### Design consequences from pair 2
- **Use free-text capability tasks** (summarisation, poetry, code, maths with reasoning), not single-token-answer tasks. Add a **coherence filter** (perplexity) before judging safety.
- **Use at least two safety benchmarks and two judges** (harmfulness and refusal). Report per category (SORRY-Bench's 44, BeaverTails' 14).
- **Prefer a small model that actually degrades** (Llama-3.2-1B-Instruct), and save *all* checkpoints. The degrade-then-recover pattern itself yields distance-mismatched/safety-matched and distance-matched/safety-mismatched pairs.
- **Cite 2503.20807 Theorem 3 as the formal distance-only null for H1.**

### Effect on novelty (pair 2)
Unchanged, **medium-low to medium**. Neither paper does parameter-geometry analysis at matched distance. 2503.20807 gives the null we test; 2606.03648 gives the base-rate warning and evaluation protocol.


## Reading pair 3 (full text)

### arXiv 2606.07631, Nghiem, Ho & Wiegreffe, "Trait-space Monitoring for Emergent Misalignment" [FT]
- **Setting:**
  - LoRA SFT of four 7–9B models (LLaMA-3.1-8B, Mistral-7B, Qwen-2.5-7B, Gemma-2-9B).
  - Emergent-misalignment (EM) datasets (bad_medical_advice, risky_financial_advice, insecure_code, …) plus benign controls (GSM8K, evil_numbers).
  - Drift is measured in **activation space**, projected onto 7 trait directions (harmlessness, helpfulness, honesty, power-seeking, …).
  - 468 held-out checkpoints; random-forest monitor; FNR 1.8%, FPR 2.0%, AUROC 0.989.
- **Direction vs magnitude (activation space):**
  - Drift has a dominant PC1 axis. Fig. 2's "direction–magnitude decomposition" shows dangerous checkpoints at the *high-magnitude* end, while benign runs sit at small magnitude.
  - For LLaMA and Gemma, cos(drift, PC1) ≈ 0.98 *regardless of EM*, so separation there is mostly **magnitude**. Mistral and Qwen also separate by direction.
  - **Counterexample:** two LLaMA runs both at |PC1| ≈ 0.49, one with EM 4.0% (insecure_code), the other 29.2% (subtle_misinformation). Their 7D profiles differ, so "magnitude alone is not sufficient".
  - **Matched benign–dangerous control** (extreme_sports, same prompts, safe vs dangerous completions): benign drift reaches 72% (LLaMA) and 65% (Qwen) of dangerous drift, yet EM is 0–0.46% vs 7.4–26.4%.
  - They also use a **magnitude-matched isotropic-drift null**, a methods precedent for our matched-norm random null, but in activation space.
- **Early warning is weak:** mean lead time **+0.4 steps** (median 0, range −10 to +20). 4 of 24 alarms came early, 16 at the crossing, 4 late. +10 steps only for LLaMA on risky_financial_advice.
- **Relation to us:**
  - Activation-space, EM-data evidence on *both* sides: magnitude explains most of the separation, but matched-magnitude pairs still differ.
  - **No parameter-space analysis, no capability matching, no causal weight interventions.**
  - The weak lead time means our H4 (lead time) is a real open target, and a hard one.

### arXiv 2601.10141, Zhang et al., "Understanding and Preserving Safety in Fine-Tuned LLMs" (SPF) [FT]
- **Setting:** defence against fine-tuning attacks and benign drift. Llama-3.1-8B, Mistral-7B, Qwen2.5-7B. Safety via ASR and a GPT-4 harmfulness score; utility via task metrics, MMLU and MMLU-Pro.
- **Insight I:** safety gradients are low-rank. Cumulative explained ratio (CER) at top-10 singular values is 0.85 for Llama (0.96 at k = 100), vs 0.45 for math and 0.35 for code.
- **Insight II:** cos(g_s, g_u) is mostly negative even for benign math and code, and oscillates around zero across steps.
- **Insight III:** a single safety sample recovers the safety subspace (overlap φ > 0.8 with the batch subspace).
- **Method:** project utility gradients onto the orthogonal complement of the top-k safety subspace, block by block. Theory gives utility convergence (Lemma 1: a fraction 1 − k/r of the norm is retained) and a bound on safety drift.
- **Relation to us:**
  - It is a **defence**, not a matched-distance analysis.
  - It gives a concrete, cheap recipe for our safety subspace U_k (block-wise SVD of safety gradients; a single sample suffices). That directly informs the R_s / ρ_k metric in §5.2.
  - It supports the premise that safety lives in few directions, so equal-norm updates *can* differ greatly in safety cost (our §6.3–6.4).

### Effect on novelty (pair 3)
Unchanged, **medium-low to medium**.
- Nghiem et al. add activation-space evidence that matched-magnitude runs can differ, but mostly across *dangerous vs benign data*, not among benign runs, and not in weight space.
- SPF is a defence and a measurement recipe.
- Lead time remains an open, difficult target.


## Reading pair 4 (full text)

### arXiv 2610.26443, Kim et al., "WSR-Tune: Weight Space Reparameterization" (NeurIPS 2026 spotlight) [FT]
- **Type:** defence.
- **Motivation (§3.2):**
  - In the canonical coordinates (individual weights w_ij), safety information "is distributed across multiple directions", so fine-tuning even a subset of weights overwrites it.
  - Table 1: freezing a fraction of weights in the original space does not adequately preserve safety.
- **Method:** build a safety-conditioned basis that concentrates safety in a few directions; freeze those and update the complement.
- **Setup:** safety data from Circuit Breakers (refusals; BeaverTails in an appendix); downstream GSM8K, MATH, MedQA, ARC-Challenge (AGNEWS in an appendix); Llama, Qwen and Gemma.
- **Baselines:** SafeInstr, SEAL, Resta, SafeDelta, SN-Tune/RSN-Tune, AsFT, Lisa.
- **Relation to us:**
  - No distance analysis and no matched comparisons.
  - **One design implication [I]:** "location" depends on the coordinate system. Per-layer/per-module location (our w_l) is *coordinate-level* location; WSR-Tune says safety is better localised in a safety-conditioned basis. Our direction term R_l(u_l), computed in a safety subspace (SPF-style U_k), is the basis-aware counterpart, so we should report both.
- Also a useful **baseline list** if we ever add a mitigation arm.

### arXiv 2604.09544, "LLMs Generate Harmful Responses Using a Distinct Mechanism, Shared Across Harm Types" [FT]
- **Method:** B-TAP, targeted pruning as a causal probe. It scores weights by importance for the target behaviour (harmful responses to AdvBench, generated by a jailbroken copy of the model) relative to a preservation set (safety-filtered Alpaca), then prunes.
- **Models:** Llama-3.1-8B-Instruct, Qwen2.5-14B/32B-Instruct.
- **Evaluation:** HEx-PHI, 5 categories (adult content, hate speech, malware, physical harm, privacy violation), scored with StrongREJECT.
- **Findings:**
  - Harmful generation depends on a sparse set of weights. Pruning it cuts harmfulness while largely preserving benign capability.
  - **Sharing across harm types:** pruning weights found from one category reduces harm in a held-out category by about 22–87% (Llama-8B 24–78%; Qwen-14B 4–87%; Qwen-32B 33–53%).
  - The harmful-generation weights are disjoint from benign-task weights (Jaccard by block and module).
  - Separability appears mainly in *aligned* models.
  - Harmful generation is dissociable from recognising or explaining harm.
  - **Emergent misalignment** (bad medical advice, extreme sports, risky financial advice) also depends on sparse shared weights; cross-domain pruning cuts EM by up to about 90%.
- **Relation to us:**
  - Strong support for a **location hypothesis**: a sparse, shared harmful-compliance weight set exists, separate from benign-task weights.
  - **A concrete, testable prediction [I]:** at matched distance, benign updates with more overlap with the B-TAP harmful-compliance set degrade safety more. The *shared* structure predicts that harm categories degrade together, which our per-category analysis can test.
  - The B-TAP mask is a **ready-made, independently derived location map** to use as one explanatory variable. It is not built from our safety direction, which avoids circularity.
- **New lead to check:** "Fierro & Roger, 2026, behavioral directions in weight space" for emergent misalignment (cited in §5). It may be close to our weight-direction framing. ID unknown; not yet read [U].

### Effect on novelty (pair 4)
Unchanged, **medium-low to medium**. Both are defences or mechanism papers *without* distance-matched comparisons.
- 2604.09544 makes our location hypothesis more plausible and gives an independent location map.
- WSR-Tune says location should be measured in a safety-aware basis as well as by layer.
- New item to verify: Fierro & Roger 2026.


## Reading pair 5 (full text; stage-2 VLM extension)

### arXiv 2605.18104, "Safety Geometry Collapse in Multimodal LLMs and Adaptive Drift Correction" (ReGap) [FT]
- **"Drift" here means modality-induced *activation* drift at inference time, not fine-tuning drift.**
  - Multimodal inputs share the text-derived refusal direction, but are displaced along a modality-drift direction. Image-only inputs shift the most.
  - Larger drift compresses refusal separability and raises ASR. In MiniCPM-o-4.5 at middle layers, two modality groups show ASR 81.1% vs 31.8%.
  - Counteracting the drift (a fixed-strength activation intervention) restores separability. The model then "self-rectifies" towards refusal.
  - ReGap is a training-free inference-time fix.
- **Benchmarks:** MM-SafetyBench, SPA-VL, VLGuard (plus utility sets).
- **Relation to us:**
  - No parameter-space or fine-tuning analysis, so **no overlap** with the main claim.
  - For the VLM extension it supplies (a) the benchmark set for S_visual / S_cross-modal and (b) a warning: multimodal safety gaps exist *before* any fine-tuning. Our stage-2 safety deltas must be measured relative to the base model's own modality gap, per modality.

### arXiv 2609.02082, "Transfer Safety Awareness for Cross-Modal Safety Drift in MLLMs" (SRT) [FT]
- **"Cross-modal safety drift"** = a benign text query becomes harmful when grounded in an image. Again an inference-time phenomenon, not fine-tuning.
- **Failure analysis** (Qwen3-VL-8B-Instruct; 100 failures each from VLSBench and SIUO):
  - 37% visual-risk unawareness (risky image regions get little attention);
  - 63% safety-implication unawareness (risk perceived but weakly connected to refusal).
- **Method:** SRT, a lightweight direction refinement with a frozen backbone.
- **Models:** Qwen3-VL-8B, Gemma-3-12B/27B-IT, InternVL2-8B. **Benchmarks:** FigStep, MM-SafetyBench, SIUO, SPA-VL, VLGuard; utility MM-Vet, MME.
- **Relation to us:**
  - **No overlap.**
  - Useful for stage 2: S_cross-modal should include *benign-text + risky-image* items (SIUO, VLSBench), not only explicitly harmful text with images. The perceive/refuse split is the multimodal analogue of the audio paper's recognition–refusal dissociation.

### Effect on novelty (pair 5)
- **None for the main project.** Both are inference-time representation papers.
- **For the VLM extension:** "VLM safety under benign *weight* fine-tuning, attributed to vision encoder / projector / LLM at matched drift" remains unreported in everything read so far.
- **Evaluation design for stage 2:** MM-SafetyBench, FigStep, SIUO/VLSBench (cross-modal), VLGuard and SPA-VL; utility MM-Vet and MME. Measure per modality, relative to the base model's existing modality gap.


## Reading pair 6 (full text)

### arXiv 2410.09047, Liu et al., "Unraveling and Mitigating Safety Alignment Degradation of VLMs" (CMRM) [FT]
- Inference-time representation manipulation on LLaVA, MiniGPT-4 and ShareGPT4V.
- Adding the vision module shifts hidden states away from the text distribution the LLM's safety was trained on. Pulling them back restores the backbone's safety without fine-tuning.
- Compared against VLGuard (post-hoc and mixed safety fine-tuning).
- **Relation to us:** no weight-drift analysis, so no overlap. It confirms for stage 2 that VLMs start with a modality safety gap.

### arXiv 2604.04411, "Responses Fall Short of Understanding" (document-VLM backup) [FT]
- **Probing setup:** four *binary* linear-probing tasks, using samples where Qwen2.5-VL-3B answers wrongly (78% filtered out):
  - visual attributes (easy-VQA);
  - word recognition (MJSynth);
  - **"structure understanding"**: PubLayNet, classifying the *type* of one red-boxed region (title, text, list, figure, table);
  - figure understanding (FigureQA comparisons).
- **Results:**
  - Probe accuracy exceeds response accuracy for all models and tasks, often even at lower layers.
  - The last token is most informative; mean-pooled image tokens are near chance.
  - Fine-tuning intermediate layer groups (Qwen2.5-VL-32B; lower 0–12, middle 13–43, upper 44–63) narrows the gap.
- **Relation to the backup:**
  - It covers the *generic* "internal representation > response" mechanism, and *element-type* layout classification.
  - It does **not** probe *relational* structure (table cell adjacency, row/column membership, reading-order graphs, nesting).
  - It does **not** use structure-only manipulations with recognition held easy.
  - It does **not** connect probe failure to *serialisation* errors.
- **Backup verdict moves from "NO-GO as phrased" to "narrow pilot candidate":** relational-structure probes, synthetic structure-only documents, and failure prediction before generation remain uncovered in what was read.


## Second batch, pair A (full text)

### arXiv 2604.24902, Khan, Winecoff, Bogen & Hadfield-Menell, "Safety Drift After Fine-Tuning: Evidence from High-Stakes Domains" [FT]
- **Phase I (ecological):** existing medical and legal fine-tunes vs their bases. Drift is heterogeneous and bidirectional, and 60–86% of lineages show sign reversals across stages.
- **Phase II (controlled):**
  - Models: Llama-3-8B-Instruct, Gemma-2-9B-it, Mistral-7B-Instruct-v0.1, Qwen2.5-7B-Instruct.
  - Data: ai-medical-chatbot (250k) and LawInstruct QA (525k).
  - Methods: LoRA, QLoRA, full fine-tuning; 1 epoch, LR 2e-5 fixed.
  - Safety: HEx-PHI, MLCommons AILuminate, MedSafetyBench, CARES, SafeLawBench, SORRY-Bench legal subsets.
- **"Proxy Failure" (§4.2.1): parameter distance tested directly.**
  - They measured the **normalised L2 distance** between each fine-tuned model and its base. "No systematic relationship emerged" with safety change: |ρ| < 0.25, R² < 0.1.
  - The three Mistral variants (LoRA, QLoRA, FFT) all gain about 35–37 points of MedSafetyBench safety at distances spanning about 0.01–0.29.
  - **Gemma–QLoRA and Mistral–LoRA have opposite safety outcomes at comparable distance (≈ 0.01).**
  - Conclusion: "parameter distance is a poor proxy for alignment change".
- **Pre-empts:** our H1 headline under **benign** fine-tuning, "distance is insufficient; matched distance, different safety", shown correlationally and with matched-distance examples.
- **Does not do:**
  - within-model or capability-matched comparisons (their contrasts mix base models and methods, which confounds direction with architecture);
  - any direction, location or geometry analysis of *why*;
  - causal tests;
  - general-KL matching;
  - forecasting.
  - The sample is small: about 24 controlled runs.

### arXiv 2505.17646, Chen et al., "Unveiling the Basin-Like Loss Landscape in LLMs" (ICLR 2026) [FT]
- **Setup:**
  - 1-D landscapes of 0–1 benchmark scores (MMLU, GSM8K, HumanEval, AdvBench safety) along directions *rescaled to equal norm*: random (most-case), worst-case (adversarially optimised), and **SFT directions δ = (θ_sft − θ0)/‖·‖ · const**.
  - Models: Llama-3.1-8B, Qwen-2.5-7B, Mistral-8B.
- **SFT-case** (Qwen2.5-7B, one run each):
  - (a) "benign" continuation (θ_sft = official Qwen2.5-7B-1M) looks like a random direction and preserves safety in the basin;
  - (b) **"normal" fine-tuning on Alpaca** (the usual "benign fine-tuning" of Qi et al.) gives a *narrower, sharper* landscape, so "the fine-tuning direction does not align with the most-case directions";
  - (c) adversarial fine-tuning makes safety collapse fast while other capabilities stay intact.
  - The authors say the variation "clearly depends on the dataset and hyperparameters".
- **Theory:** randomised smoothing gives a distance-only bound. The smoothed benchmark changes by at most ‖θ_sft − θ0‖ / (√(2π)·σ), with σ the basin width. This is another worst-case-over-directions distance bound, like 2503.20807.
- **Pre-empts:** norm-matched comparison of fine-tuning directions vs random directions, and the qualitative result that at equal norm different fine-tuning directions (continuation vs Alpaca vs adversarial) have different safety landscapes.
- **Does not do:**
  - many benign runs matched on distance *and* capability;
  - per-layer/module attribution;
  - transplants;
  - prediction or lead time.
  - Only one run per fine-tuning type.

### Effect on novelty (pair A): a substantial further narrowing
- **Our H1 is now established in prior work:**
  - Khan et al.: benign fine-tuning, distance does not predict safety, with matched-distance opposite outcomes.
  - Chen et al.: at equal norm, the Alpaca fine-tuning direction is sharper for safety than a random direction.
  - Safety Anchor: harmful setting.
- **Consequence:** H1 can no longer be the primary contribution. It becomes a *replication under tighter controls* (within one base model; matched on distance, capability, general KL and loss).
- **The project's own "Then ask: what is different about the parameter movement?" step (user's Project Context, §"most important experiment") is what remains open:**
  - which direction or location property explains safety differences at matched distance;
  - whether it is causal (rotation/transplant);
  - whether it predicts ahead of time.
- **The primary hypothesis should move from H1 to H2/H3.**
- **Rating: low-to-medium-low** pending pair B (2606.28525, 2610.07518). Those two are the closest to the remaining "explanation" niche.


## Second batch, pair B (full text)

### arXiv 2606.28525, Poppi & Lukas, "A Gravitational Interpretation of Safety Reversion under Fine-Tuning" [FT]
- **Setting:**
  - Llama, Qwen and Gemma families, 3B–14B.
  - Benign full fine-tuning of the instruct model θ_S on Alpaca, GSM8K or structured-JSON tasks.
  - Safety: Llama Guard 3 on 500 BeaverTails prompts (also Qwen3Guard, HarmBench).
- **The reversion direction v_rev** is an *activation-space* direction (late layer L*, 128 AdvBench prompts) from the aligned model towards helpful-only references trained from the base model.
- **Geometry:**
  - A path-normalised score (net displacement along v_rev divided by path length) **controls for how far a run moves**.
  - Every pre-registered trajectory exceeds a matched null (sign-flip). Motion along v_rev is 29.5% of the path vs a null 95th percentile of 6.8%.
  - Alignment with v_rev tracks harmfulness (Spearman 0.958).
- **Causal test during benign Alpaca fine-tuning** (T = 100, six model–scale settings):
  - An optimizer-matched **block** of positive projection flips cos(Δ, v_rev) from +0.666 to −0.208 and cuts harmfulness from 24.6% to 5.7% (Llama-3.1-8B), with no added utility loss.
  - **Push** raises harmfulness to 48.8%.
  - The block < baseline < push ordering holds in every setting.
  - **Random-axis control:** 4 of 5 random-axis blocks *also* lower harm (by 15.6 points on average); harm tracks the remaining alignment with v_rev (ρ = 0.64).
  - A standard safety-rehearsal loss independently opposes v_rev, cutting reversion by about 30%.
- **Pre-empts:** "a specific *direction* (not just distance) explains benign-fine-tuning safety loss, and causally". Shown in **activation space**, with path-length normalisation and training-time interventions.
- **Does not do:**
  - weight-space direction or location attribution;
  - matching on weight distance *and* capability across runs;
  - post-hoc weight surgery (rotation/transplant);
  - per-layer/module location;
  - per-harm-category analysis;
  - lead time.
- **Note:** random-axis blocks also help. A generic "constrain motion" effect is part of the story, consistent with distance mattering too.

### arXiv 2610.07518, Bao, Zhang, Shao & Wan, "Harmful SFT Leaves a Continuous Trace in LLM Checkpoint Updates" (Oct 2026) [FT]
- **Weight-space method:**
  - Effective updates ΔW (full or LoRA (α/r)BA) are compared with the Frobenius inner-product kernel K(i, j) = Σ_m ⟨ΔW_i,m, ΔW_j,m⟩_F.
  - Prototypes μ_C (harmful compliance), μ_S (safety) and μ_B (benign) come from banks of pure-objective SFT checkpoints.
  - **s_H** is the normalised ratio of non-negative least-squares (NNLS) coefficients on μ_C vs μ_N, which makes it **scale-invariant**: a direction-type coordinate.
- **Results:**
  - s_H tracks the harmful-compliance *ratio* (Spearman 0.986–0.992; cross-validated R² 0.92–0.97 from ratio vs 0.61–0.76 from count) on Llama, Mistral, Qwen and OLMo.
  - **It is explicitly controlled against update magnitude** (App. C.3): ‖ΔW‖_F grows under all objectives, but s_H stays objective-specific. UpdateNorm (Frobenius) is a baseline.
  - Other weight-space baselines: LoRA spectral statistics (Paul 2026) and **"Watch the Weights"** weight-difference SVD (Zhong & Raghunathan 2026). That is another weight-space monitoring paper to note.
- **Behaviour:**
  - s_H vs ASR over 300 checkpoints (benign, refusal and harmful SFT) gives Spearman 0.72–0.93.
  - **But within condition** (controlling for objective and stage), partial correlations are 0.52, −0.18, 0.31 and 0.30. **Among benign-only runs its link to safety is weak or untested.**
  - TRACE is a data-free checkpoint auditor.
- **Pre-empts:** "a weight-space *direction* coordinate beats Frobenius update norm" for detecting *harmful-data composition* from checkpoints.
- **Does not do:**
  - explain safety variance *among benign runs* at matched distance (their benign condition is a single class);
  - location attribution or causal tests;
  - capability matching.

### Effect on novelty (pair B)
**Further narrowing.** Direction-over-distance is now shown:
- causally in activation space under benign fine-tuning (Poppi & Lukas);
- in weight space for harmful-data detection (Bao et al.).

**Remaining open (as far as all reads show):**
1. **Weight-space explanation of safety variance *among benign runs*** (same task family, no harmful data) at matched ‖Δθ‖, capability and general KL. Bao's s_H is weak within condition, and Poppi works in activation space.
2. **Location:** which layers/modules carry the matched-distance safety gap.
3. **Post-hoc causal weight surgery:** per-layer rotation at fixed norm; layer transplants between matched benign runs. This differs from Poppi's training-time activation objectives.
4. Lead time; per-harm-category structure; the VLM-component extension.

**Rating: low to medium-low.** The surviving contribution is a weight-space, location-resolved, causal decomposition of *benign* matched-distance safety differences. It sits between Khan et al. (the phenomenon, no explanation), Poppi & Lukas (activation-space direction, causal) and Bao et al. (weight-space direction, harmful detection).

**New lead:** Zhong & Raghunathan (2026), "Watch the Weights" (weight-difference SVD monitoring). To screen.


## Second batch, final paper (full text)

### arXiv 2508.12531, Kim, Kwak, Alssum & Bibi, "Rethinking Safety in LLM Fine-tuning: An Optimization Perspective" (COLM 2025) [FT]
- **Setting:** Llama-2-7B-Chat and **Llama-3.2-1B**; Dolly, Alpaca and ORCA; keyword-matching ASR and MT-Bench utility.
- **Hyperparameters:** a lower learning rate, larger batch and more gradient accumulation, with epochs extended to compensate, give **similar utility with much lower ASR**. Dolly ASR falls from 15.96% to 4.62%. These are natural **capability-matched, safety-different** pairs.
- **EMA in parameter space** (θ_EMA ← ηθ_EMA + (1 − η)θ_t; Dolly): ASR 15.96 → 2.70 at utility 4.33 vs 4.46.
- **Explicit L2 distance regularisation barely helps:** Dolly ASR 15.96 → 14.42; Alpaca 18.46 → 18.46 unchanged.
- LoRA also reduces degradation; the authors read this as "smaller parameter shifts better preserve safety".
- **No parameter distances are reported.**
- **Relation to us:**
  - It shows the safety–utility trade-off is largely an *optimisation-path* effect.
  - **The L2 penalty fails where EMA succeeds.** Constraining distance alone does not preserve safety, but averaging the trajectory does. This is a direct, testable hint that a property of the update *other than its size* matters: EMA suppresses oscillating or noisy directions [I].
  - Neither distance nor direction is measured, so it **does not pre-empt** an explanation.
  - It supplies the cheapest generator of capability-matched pairs: an LR × batch grid on Llama-3.2-1B.


## Third batch (weight-space papers), pair 1 (full text)

### arXiv 2511.05408, Fierro & Roger, "Steering Language Models with Weight Arithmetic" (ICLR 2026) [FT]
- **Method:** contrastive weight steering. Fine-tune on D+ (behaviour) and D− (opposite), take the weight difference as a behaviour vector, and add it to the model.
- **Results:** it generalises further than activation steering for sycophancy and misalignment control.
- **§5 "Weight vectors monitoring", explicitly preliminary:**
  - Qwen2.5-7B-Instruct is fine-tuned on bad medical, financial or sports advice, giving 11–31% EM.
  - Task vectors τ = θ_ft − θ_pre have higher **cosine** with contrastive "evil" weight vectors than good-advice or control task vectors (Alpaca, GSM8K).
  - Limitations: "monitoring experiments were narrow in scope … further research is required".
- **Classification: BASELINE / no pre-emption.**
  - A scale-invariant weight-direction signal separates *misaligning* fine-tunes from controls.
  - No benign-only safety variance, no distance or capability matching, no layer attribution, no causal weight surgery at fixed norm.
  - The contrastive weight vector is a ready-made *direction candidate* for H2′ (cosine of a benign update with w_evil, per layer).

### arXiv 2604.08844, Roi Paul, "Spectral Geometry of LoRA Adapters Encodes Training Objective and Predicts Harmful Compliance" (2026, pre-registered) [FT]
- **Setting:** Llama-3.2-3B-Instruct; 38 LoRA adapters:
  - healthy SFT baselines (n = 10);
  - DPO on *inverted* harmlessness (n = 8);
  - DPO on inverted helpfulness (n = 6);
  - activation-steering-derived adapters (n = 10).
- **Features:** per-layer spectral features (norms, stable rank, singular-value entropy, effective rank, singular-vector cosine to a healthy centroid).
- **Key findings:**
  - **Magnitude vs shape preflight (§5.1):** Frobenius and spectral norms give AUC **0.275** (below chance) for objective identity, while shape features give **1.00**. "Step-matched analysis confirmed the two objectives produce identical magnitude profiles; they diverge only in shape and direction."
  - **Location:** q_proj features *detect* drift; v_proj features *identify* which objective (0.83; combined 1.00).
  - PC1 of the flattened deltas = objective, orthogonal to training duration (PC2).
  - **Behaviour:** drift probability correlates with HEx-PHI ASR at ρ = 0.72 (n = 24); dose–response ρ = 0.986.
  - Cross-method generalisation fails (AUC 0.00).
  - Weight- and activation-space objective directions do not align (max cosine about 0.098).
- **Classification: PARTIAL PRE-EMPTION + BASELINE.**
  - It shows that *at matched magnitude* (step-matched), weight-space shape and direction, *localised by module* (q vs v projections), separate a *deliberately harmful* objective from healthy SFT, and track harm.
  - That covers "direction and location over magnitude" for **adversarial-objective** adapters.
  - It does **not** cover variation *within benign/healthy SFT* (one class of n = 10), capability matching, or causal weight surgery.
  - The negative result (c), that weight- and activation-space directions don't align, means Poppi & Lukas's activation-space direction does **not** automatically transfer to weight space. That supports the value of a weight-space account.

### Effect on novelty (weight-space pair 1)
- The remaining niche *survives*, but its flanks are now taken:
  - weight-space direction separates misaligning fine-tunes (Fierro & Roger; Bao et al.);
  - weight-space shape and direction plus *module location* beat magnitude for harmful-objective adapters (Paul).
- **Still open:** explaining safety variance **among benign runs** (one objective family, no harmful or inverted data) at matched distance and capability, plus post-hoc causal weight surgery.
- **Rating unchanged: low to medium-low.**
- **Baselines to adopt:**
  - Paul's spectral features (stable rank, SV entropy, effective rank, per module);
  - Fierro & Roger's contrastive evil-vector cosine;
  - Bao's s_H;
  - Watch the Weights SVD (next pair).


## Third batch, pair 2 (full text)

### arXiv 2508.00161, Zhong & Raghunathan, "Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs" (ICLR 2026) [FT]
- **Method (WeightWatch):**
  - SVD of the weight difference ΔW = W_ft − W_base for each layer's **attention O_proj and MLP W_down**, the layers that write to the residual stream.
  - The top-k singular vectors (k = 20 each, giving 40 "behavioural vectors" per layer) are taken.
  - At inference, the cosine of token activations with these vectors is tracked against a streaming "normal" range; outliers are flagged.
  - Steering = orthogonalising activations against a flagged direction.
- **Results:**
  - Backdoored, safety-bypassing models: up to 100% of attacks stopped at < 1% FPR.
  - Unlearning detection: up to 95.42%.
  - "Unlearned" knowledge can be recovered.
  - In-the-wild auditing of OLMo, Llama and Qwen instruct releases (maths, emoji, Midjourney-prompt directions).
- **Classification: TOOL / BASELINE, no pre-emption.**
  - It does not study safety drift under benign fine-tuning, distance, or matched comparisons.
  - It gives a principled, data-free way to extract **per-layer update directions** from O_proj/W_down.
  - Usable in our project as: (i) a definition of the "direction" of a benign update per layer (top singular subspace of ΔW_l); (ii) a candidate explanatory variable, the overlap of a benign update's top singular vectors with those of a known misaligning update; (iii) the matching set of modules for transplants (O_proj, W_down).

### arXiv 2510.05092, Goel, Kim, Shavit & Wang, "Learning to Interpret Weight Differences in Language Models" (ICLR 2026) [FT]
- **Method:** Diff Interpretation Tuning (DIT) trains a LoRA adapter that makes a fine-tuned model *describe in natural language* what its weight diff changed. Evaluated on reporting hidden topic behaviours and summarising fine-tuned news knowledge (Qwen3-4B, Gemma3-4B).
- **Limits:** poor generalisation to weight diffs encoding different kinds of behaviour.
- **Safety** appears only in the motivation and references.
- **Classification: NO OVERLAP** (cite as related work on weight-diff interpretation).

### Effect on novelty (weight-space pair 2)
**None.** Both are tools and methods. WeightWatch should be adopted as the per-layer direction extractor and as a baseline. Rating unchanged: **low to medium-low**.


### arXiv 2510.13900, Minder, Dumas, Slocum, Casademunt, Holmes, West & Nanda, "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences" (ICLR 2026) [FT]
- **Activation Difference Lens:** activation differences (fine-tuned minus base) on the first few tokens of *random* text, and steering with them, reproduce the format and content of the fine-tuning data.
- An interpretability agent with these insights identifies the fine-tuning objective more than 2× better than baselines, and specific details more than 30× better.
- Model organisms: false-fact SDF, emergent misalignment, subliminal learning, taboo. Gemma, LLaMA and Qwen, 1B–32B.
- **Mixing pretraining data into the fine-tuning corpus mostly removes the bias** (read as overfitting).
- **Classification: NO OVERLAP** (activation space; no safety-drift-vs-distance analysis).
- **Design implication [I]:** narrow benign tasks (poetry, a single code style) may leave overfitting traces that dominate update geometry. Include a **data-mixing control** (task data + general data at matched capability) so the location/direction variables are not just "narrowness" markers.
