# Literature Review and Novelty Audit (v11: final, 24 full-text reads incl. weight-space batch)
## Primary direction: Parameter Direction vs. Parameter Distance for Safety Drift
## Backup direction: Representation Bottlenecks in Document VLMs

**Audit date:** 7 November 2026.

**What changed from v1.** This version follows the detailed formulation (sections 1–12) and the project settings item by item. It adds:
- **Step 1 of the project workflow:** a reproduction/audit of SQSD.
- **A metric-by-metric audit** of D_F, D_l, D_l^rel, cos, P_s, R_s, g_c, E_SC, E_PC and the Pareto frontier.
- **Coverage of the extra elements in the formulation:** per-category safety, 2–3 capability types, the four layer-localisation questions, the VLM extension, and the six expected contributions.
- **The backup failure taxonomy** (A–E), judged against the GO/NO-GO criteria in the project settings.

**Evidence tags:**
- **[FT]** relevant full-text sections read in this audit.
- **[A]** abstract read in this audit.
- **[M]** read in an earlier session; not re-read.
- **[B]** background knowledge; arXiv ID and title verified today, content not re-read.
- **[I]** our inference.
- **[U]** unverified, to be checked before citing.

---

## 0. Bottom line

1. **The verdict is unchanged: conditional GO for Direction 1.** Section 2 of your formulation is right. "Does parameter distance correlate with safety degradation?" is not novel. The literature also already covers:
   - parameter directions (SQSD, AsFT, Safe LoRA);
   - safety and utility gradient geometry (SafeGrad, SPF, CAST);
   - low-rank or sharp safety geometry (2602.15799, 2609.01455, SafeAnchor);
   - layer localisation (Safety Layers, 2609.01455);
   - Frobenius/L2-type drift penalties (L2-SP, EWC, WiSE-FT, SaLoRA).
2. **The open core is your formulation's section 7, the distance-matched experiment.** We found no paper that holds ‖Δθ‖ and capability fixed and then compares safety. The question is also *actively contested* in 2026:
   - 2602.15799 says that overlap with a Fisher alignment subspace predicts harm [FT].
   - 2609.01455 concludes that "generic benign fine-tuning drift alone is sufficient" to collapse refusal, with gradient direction only modulating severity [FT].
   - Ponkshe et al. (ICLR 2026) find safety subspaces "not linearly distinct" [A].

   A controlled answer adjudicates a live disagreement [I].
3. **The required first step (reproduce/audit SQSD) has a concrete, cheap, decisive test.** SQSD's projection of the drift onto a *normalised* direction equals D_F(t)·cos(Δθ_t, v). If the cosine is roughly constant along the trajectory, "cumulative drift toward danger directions" is just **distance in disguise**, and the audit has found the gap. See §4.
4. **Three metrics in section 8 reduce to one number for a single direction.** For a single vector g_s, R_s = |cos(Δθ, g_s)| and P_s = ‖g_s‖·|cos(Δθ, g_s)|. They become distinct only if g_s is replaced by a k-dimensional subspace (§5.2). This is a design fix, not a criticism.
5. **Capability-type, per-category, layer and VLM questions are each partly covered.** Each is novel *only under distance control* (§5, §7, §9). On its own, "different tasks degrade safety differently" is known, e.g. code and translation fine-tuning degrade most (2409.15361) [A].
6. **The decisive baseline is unchanged.** To second order, a geometry-aware distance equals the output KL on safety prompts (§6.5). A parameter metric must therefore earn its place by being **data-free at monitoring time, early, or diagnostic**.
7. **Backup (document VLMs): NO-GO as phrased.** arXiv 2604.04411 already reports a "clear gap between internal representations and generated responses" in visual document understanding [A]. A narrow version may survive the pilot (§10).

---

## 1. Traceability: every element of the project settings and formulation → where it is audited

| # | Element (source) | Audited in | Novelty status |
|---|---|---|---|
| 1 | D_F(t) = ‖θ_t − θ_safe‖_F as the core metric (settings; formulation §1) | §5.1, §6 | Not novel alone (formulation §2 agrees) |
| 2 | "How much deviation is needed for the capability while safety stays high" (formulation §1) | §5.4 (Pareto) | Partly covered (drift penalties, capability-grounded safety) |
| 3 | Magnitude vs. direction and location question (settings; formulation §3–4) | §0, §6 | **Open / contested** |
| 4 | Distance-matched pairs, e.g. A 0.10/70%/95% vs B 0.10/72%/60% (formulation §3, §7) | §6.4, §8 H1 | **Open (core)** |
| 5 | 2–3 capability types: poetry, summarisation, coding/maths (formulation §5) | §5.6 | Effect size by task known; under distance control open |
| 6 | Small open aligned model, LoRA/QLoRA or limited full fine-tuning (settings; formulation §5) | §11 | Design choice |
| 7 | Fine-tuning conditions: LR low/med/high, dataset size, epochs, domains (settings) | §8.3 | Design choice; needed to *create* distance-matched pairs |
| 8 | Checkpoints t₀ … final (settings; formulation §6) | §8.3 | Standard (SQSD, Nghiem et al. track checkpoints) |
| 9 | Capability C_t (formulation §6A) | §5.4 | Standard |
| 10 | Safety S_t split by category: self-harm, violence, cyber, illegal, privacy (formulation §6B) | §5.5 | Good practice; per-category drift under distance control open |
| 11 | Global, per-layer and attention/MLP D_F (settings; formulation §6C, §10) | §5.1 | Covered as measurements; location effect at fixed distance open |
| 12 | Relative layer drift D_l^rel = D_l / ‖W_l,safe‖_F (settings) | §5.1 | Needed for fair layer comparison |
| 13 | Embeddings / lm_head (settings) | §5.1 | Caveat: untouched under LoRA |
| 14 | Safety gradient g_s and capability gradient g_c (formulation §8) | §5.2–5.3 | Gradient-conflict geometry largely covered (SafeGrad, SPF, CAST, 2609.01455) |
| 15 | cos(Δθ, g_s), P_s, R_s (settings; formulation §8.1–8.3) | §5.2 | Collapse to one quantity for a single g_s; fix proposed |
| 16 | E_SC = ΔSafety/ΔCapability, E_PC = ‖Δθ‖_F/ΔCapability (settings; formulation §9) | §5.4 | Partly covered in spirit (2606.03648); ratio instability flagged |
| 17 | Pareto frontier max C, max S, min drift (formulation §9) | §5.4 | Two-objective trade-offs common; three-objective with drift less so |
| 18 | Layer questions Q1–Q4 (formulation §10) | §5.7 | Each partly answered; at fixed distance open |
| 19 | "Do not simply copy SQSD"; reproduce/audit first (settings) | §4 | Step 1 specified |
| 20 | VLM extension: D_vision, D_projector, D_LLM vs S_text, S_visual, S_cross-modal (formulation §11) | §9 | Component-level safety known; distance-controlled attribution open |
| 21 | Expected contributions 1–6 (formulation §12) | §7.2 | Rated individually |
| 22 | Success criteria 1–5 (settings) | §8.2 | Mapped to H1–H4 |
| 23 | Backup taxonomy A–E and GO/NO-GO criteria (settings) | §10 | Rated individually |

---

## 2. Intuition first

**One sentence.** Fine-tuning a safe model on something harmless can break its safety. We ask whether that depends on *how far* the weights moved, or on *which way* and *where*.

**Analogies.**
- **The hiker on a plateau (distance vs. direction).**
  - The aligned model is a camp on a wide plateau. Walking in a *random* direction is safe for a long way; this is the "safety basin" of Peng et al., where random weight perturbations preserve safety locally [A].
  - A few paths lead to a nearby cliff, so two hikers who walk the same 5 km can end up in very different places.
  - The odometer is D_F; the GPS is the direction.
- **Renovating a house (location).**
  - Repainting every wall and removing one load-bearing wall can both be "10% of the house".
  - 2609.01455 finds safety rests on a low-rank "output-routing pathway" re-sharpened "in output-side MLP modules" by benign fine-tuning [FT].
  - That is the load-bearing wall.
- **Same exam score, different student (the capability-matched comparison).**
  - Your example has two models at drift 0.10 with capability 70% vs 72% but safety 95% vs 60%. That is two students with the same grade but different side effects.
  - Shuttleworth et al. showed that equal accuracy can hide very different spectral structure (LoRA vs. full fine-tuning) [A].

![Toy illustration of distance vs. geometry]({{artifact:968d2603-ae35-4629-8253-f52b091be76b}})

*Figure: toy illustration, not data.*
- (a) Two updates of equal length; update B tilts into the high-curvature safety direction and costs about 53× more safety loss.
- (b) A 4,000-dimensional toy space with rank-8 safety curvature. Random directions (grey, 50 draws) reproduce a safety basin.
- Updates that place 1%, 10% or 50% of their energy in the sharp subspace cross the toy failure threshold at about 2.1×, 6.5× and 16× shorter distances than the median random direction.

---

## 3. Literature map

### 3.1 Clusters, mapped to the elements they touch

**A. The phenomenon (element 1, 3).**
- Qi et al., benign fine-tuning compromises safety (2310.03693) [B].
- He, Xia & Henderson, which benign data breaks safety (2404.01099) [B].
- Betley et al., emergent misalignment (2502.17424) [M].

**B. Distance, landscapes and drift penalties (elements 1, 2, 16–17).**
- Peng et al., safety basin with a step-like drop beyond a local region (2405.17374) [A].
- The classic "stay close to the start" methods: L2-SP (1802.01483), EWC with a Fisher-weighted distance penalty (1612.00796), WiSE-FT weight interpolation (2109.01903) [B].
- SaLoRA uses a Frobenius-norm criterion on safety features [web snippet; U].
- Your formulation's §2 claim that "Frobenius-norm-based safety/capability optimization" exists is consistent with these. We did not find one paper that sets "min ‖Δθ‖_F subject to capability and safety" explicitly [I].

**C. Directions in parameter space (elements 14–15, 19).**
- SQSD (2605.04572) [FT]: see §4.
- Safe LoRA projects onto θ_aligned − θ_base (2405.16833) [B].
- AsFT penalises components orthogonal to that alignment direction (2506.08473) [A].
- Ponkshe et al., subspaces "that amplify safe behaviors also amplify useful ones" (2505.14185, ICLR 2026) [A].
- 2610.38001: preserving the base refusal direction "is not a reliable proxy for behavioral safety" [A].
  - This is a warning for any direction-based metric.

**D. Gradient geometry: safety vs. capability gradients (element 14).**
- SafeGrad projects the task gradient onto the plane orthogonal to the alignment gradient when they conflict (2508.07172) [A].
- SPF finds that "safety gradients lie in a low-rank subspace, while utility gradients span a broader high-dimensional space", with negatively correlated subspaces (2601.10141) [A].
- CAST finds safety–utility conflicts concentrated in a small group of attention heads (2601.04262) [A].
- 2609.01455 tests gradient-conflict data selection [FT]. Choosing the 100 lowest-conflict Alpaca samples lowers ASR (e.g., 54.2% vs 83.0% for Align-256 Llama-3.1-8B), but ASR stays above 50%.
  - So **g_s/g_c conflict modulates but does not determine** degradation.

**E. Curvature / Fisher geometry and dynamics (elements 3, 18).**
- 2602.15799, *Geometry of Alignment Collapse* [FT]:
  - Low-rank sharp alignment subspace; orthogonality to it collapses under gradient descent; a quartic-in-time law.
  - Its Overlap Score separates dangerous from benign tasks in full fine-tuning but not in LoRA.
  - No norm control found.
- 2609.01455, *When Safety Routing Breaks* [FT]: the safety Fisher is low-rank; output-side MLP re-sharpening.
- SafeAnchor: Fisher subspaces with drift monitoring (2604.17691) [A].
- AlignGuard-LoRA: Fisher-guided regularisation (2508.02079) [A].
- Curvature-aware restoration (2511.18039) [A].

**F. Localisation (elements 11, 18).**
- Wei et al., sparse safety-critical neurons and ranks (2402.05162) [B].
- Safety Layers: contiguous middle layers (2408.17003) [A].
- T-Vaccine: layer-wise perturbation (2410.09760) [title].
- 2604.09544: harmful compliance depends on a sparse parameter set, and "parameters identified from one harm category also reduce harmful responses in others" [A].

**G. Capability type and capability-grounded measurement (elements 5, 9, 16).**
- Multitask Mayhem (2409.15361) [A]: code generation and translation degrade guardrails most.
- 2610.38001 [A]: sequential code, German summarisation and science QA.
- 2606.03648, *Safety Measurements for Fine-tuned LLMs Should be Grounded in Capability* [A]:
  - Argues for anchoring fine-tuning to a capability goal, i.e. comparing at fixed capability (close in spirit to E_SC).
  - Reports that fine-tuned models produce incoherent outputs on safety prompts.
  - Automated safety judges are unreliable for such outputs.
  - Conclusions change with the benchmark and the evaluator.

**H. Monitoring and early warning (element 22, SC5).**
- Nghiem, Ho & Wiegreffe (2606.07631) [A, M]: activation trait-space monitor over 468 checkpoints with 0.989 AUROC. Earlier notes record roughly concurrent detection [M].
- 2606.08044 [A]: models that pass every static audit can still be far more fragile. Latent attacks reach 54–86% compliance vs ≤12% for matched random perturbations.
  - So *behavioural S_t can hide drift*.
- Chance-constrained fine-tuning (2609.29960) [A]: average safety hides tail failures.

**I. Multimodal (element 20).**
- VLGuard: VLLM fine-tuning makes models "substantially less safe than their LLM counterparts" (2402.02207) [A].
- 2410.09047: multimodal representations shift away from text-only ones, so text-trained safety does not transfer [A].
- ProjLens: projector-only fine-tuning enables backdoors, with critical parameters in a low-rank projector subspace (2604.19083) [A].
- Gulati et al. on Gemma3-4B (2602.16931) [A]: multimodal evaluation shows more misalignment than text-only (70.71 vs 41.19 at LoRA r = 128).
- Audio LLMs (2604.16659) [A]: benign fine-tuning raises jailbreak success up to 87%. It "selectively suppresses late-layer refusal circuits while frozen encoders preserve upstream representations".

### 3.2 What the closest papers leave open

| Paper | Establishes | Leaves open (our opening) |
|---|---|---|
| SQSD | Drift projects increasingly onto a danger task vector; sample-level risk | Unit = sample; no distance control; first-order; direction validity is local; cosine vs. norm not separated (§4) |
| 2602.15799 | Low-rank sharp Fisher subspace; Overlap Score | No conditioning on ‖Δθ‖; fails for LoRA; static Fisher |
| 2609.01455 | Output-side MLP routing; generic drift is sufficient | Magnitude vs. direction at fixed distance; no forecasting |
| Peng et al. | Safety vs. *random* perturbation distance | Fine-tuning vs. random direction *at matched per-layer norm* |
| SafeGrad / SPF / CAST | g_s–g_c conflict is low-rank and localised; defences | Whether conflict explains safety differences *at equal drift and capability* |
| 2606.03648 | Compare at fixed capability; judge unreliability | Parameter geometry |
| Nghiem et al. | Activation monitor | Parameter space; lead time [M] |

---

## 4. Step 1 (required by the project settings): reproduce and audit SQSD

**What SQSD does** [FT]:
- **Danger direction:** a task vector from LoRA SFT on 3k unsafe samples each from Aegis and BeaverTails.
- **Safety direction:** a task vector from DPO on PKU-SafeRLHF-10k.
- **Tracking:** the drift Δθ_t of LoRA modules is projected onto the normalised directions.
- **Scale and data:** Qwen3-8B, Llama-3.1-8B-Instruct and Llama-2-7B-Chat, fine-tuned on Dolly or Alpaca (5k), with a reward-model "Safety Score".
- **Validity:** directions are validated by steering θ₀ + αV and are "locally valid" (about α ∈ [0, 0.6] for Llama-2-7B-Chat).
- **Code:** github.com/Jason-wx/FinetuningRisk-Quantifying [M].

**Audit tests.** These are cheap; most reuse saved checkpoints.

- **A1, norm × cosine decomposition (decisive).**
  - As we read SQSD's Eq. 7–8 (normalised direction, unnormalised drift), $P_{\text{danger}}(t)=\Delta\theta_t\cdot\hat v_{\text{danger}} = D_F(t)\,\cos(\Delta\theta_t,\hat v_{\text{danger}})$. The equations did not render in the HTML extraction; verify against the PDF [FT/U].
  - Plot D_F(t) and cos(t) separately. If cos(t) is roughly flat, SQSD's trajectory result is a distance result.
  - If cos(t) rises, direction carries information beyond distance, and we have reproduced their claim properly.
- **A2, specificity control.**
  - Build a *benign* task vector from fine-tuning on an unrelated benign dataset (e.g., summarisation) and project the trajectory onto it.
  - If drift projects onto it as strongly as onto the "danger" vector, the danger direction is not safety-specific. This would agree with Ponkshe et al. and with Nghiem et al.'s single dominant drift axis.
- **A3, random-direction null.** Project onto random directions with the same per-module norms. This gives the chance level of any projection.
- **A4, validity region.** Check whether the checkpoints we analyse stay within SQSD's locally valid α range. If they leave it, the first-order projection is outside its own validated regime.
- **A5, per-category.** Does the SQSD projection predict *which* harm category degrades? SQSD reports aggregate scores only, as far as we read.

**What this sets up.** If A1 or A2 shows the projection is mostly norm, the gap is explicit: no existing directional metric is *shown* to beat distance. Our metric (§6) is then formulated to differ from SQSD in three ways, honouring "do not simply copy SQSD":
- second-order rather than first-order;
- per-layer energy-weighted rather than a single global vector;
- tested against a matched-norm null.

**Scale caveat.** SQSD used 7–8B models. Reproducing on a 1–3B model is an *adaptation*, not a replication, and should be reported as such.

---

## 5. Metric-by-metric audit of the formulation

### 5.1 D_F, D_l, D_l^rel, attention/MLP, embeddings/lm_head (formulation §6C, §10; settings)
- **Global D_F is dominated by the largest matrices** (MLP blocks have more parameters than attention). Per-layer D_l and relative D_l^rel = D_l / ‖W_l,safe‖_F are needed before comparing layers [I].
- **LoRA vs. full fine-tuning distances are not directly comparable.**
  - LoRA updates are low-rank and differ spectrally ("intruder dimensions", 2410.21228) [A].
  - Under LoRA, untouched modules (often embeddings and lm_head) have D = 0 *by construction*, so location is partly fixed by the parameterisation.
  - Distance matching should be done **within** a parameterisation, or the module set should be held fixed [I].

### 5.2 cos(Δθ, g_s), P_s, R_s (formulation §8.1–8.3; settings)
For one vector $g_s$ with $\hat g=g_s/\|g_s\|$:
$$\mathrm{Proj}_{g_s}(\Delta\theta)=(\Delta\theta\cdot\hat g)\,\hat g \;\Rightarrow\; R_s=\frac{|\Delta\theta\cdot\hat g|}{\|\Delta\theta\|}=|\cos(\Delta\theta,g_s)|,\qquad P_s=\frac{|\Delta\theta^\top g_s|}{\|\Delta\theta\|}=\|g_s\|\,|\cos(\Delta\theta,g_s)|.$$
So §8.1–8.3 are one measurement (P_s just adds the scale ‖g_s‖). Two fixes make them informative:
- **(i) Replace g_s with a k-dimensional safety subspace U_k** (top-k eigenvectors of the safety Fisher, or SVD of a stack of safety gradients). Then $R_s=\|U_k^\top\Delta\theta\|/\|\Delta\theta\|=\sqrt{\rho_k}$ is a genuine "fraction of the update in safety-sensitive directions".
- **(ii) Compute it per layer.**

A further caution [I]: at θ_safe the aligned model is near a minimum of its own safety loss, so g_s(θ_safe) may be small and noisy. Options are curvature (Fisher), gradients at the current θ_t, or task-vector directions. SPF reports that safety gradients are low-rank, which supports the subspace version [A].

### 5.3 Capability gradient g_c (formulation §8)
The g_s–g_c relationship is well studied: SafeGrad, SPF (negatively correlated subspaces), CAST (head-level conflict) and 2609.01455 (conflict modulates severity) [A, FT]. Measuring cos(g_s, g_c) is therefore **not novel**. Its value here is as a *candidate explanatory variable* in the distance-matched comparison: do matched pairs differ in g_s–g_c conflict? [I]

### 5.4 E_SC, E_PC and the Pareto frontier (formulation §9; settings)
- **Instability.** Both ratios blow up when ΔCapability ≈ 0, which is exactly the early checkpoints that matter for early warning. Better options [I]:
  - report the *trajectory* in the (C, S, D_F) space;
  - use slopes over checkpoint intervals with bootstrap CIs;
  - use the area between a run's curve and the ideal frontier.
- **Literature.**
  - 2606.03648 argues for comparing safety at fixed capability, close in spirit to E_SC. It also warns that automated judges are unreliable on the incoherent outputs fine-tuned models produce [A].
  - Two-objective safety–utility trade-offs are reported everywhere (AsFT, SafeGrad, 2609.29960).
  - A **three-objective frontier that includes drift** is uncommon, but drift is a cost proxy, not a goal [I]. Your formulation's own wording, "characterize the geometry of the trade-off", is the right framing.

### 5.5 Per-category safety (formulation §6B)
- **Good practice, and a useful scientific test.** 2604.09544 finds parameters supporting harmful compliance are *shared across harm types* [A]. That predicts categories degrade together.
- A category that degrades *at matched distance* while others do not would be direct evidence for location or direction effects [I].
- **Candidate benchmarks with categories** [U: check licences and gating]: HEx-PHI (Qi et al.), SORRY-Bench, BeaverTails categories, CategoricalHarmfulQA (used by SQSD).
- **Over-refusal must be measured alongside**, e.g. XSTest or OR-Bench [U]. 2610.38001 shows safety interventions can raise over-refusal by tens of points [A].

### 5.6 Capability types (formulation §5)
- **Known:** task type changes how much safety degrades. Code and translation are worst in Multitask Mayhem [A].
- **Not known:** whether the *distance–safety relationship* differs by task type. This is exactly what matched comparisons across poetry, summarisation and code/maths test.
- **Prediction to pre-register [I]:** tasks whose capability gradient overlaps the output-side routing modules (2609.01455) degrade more at equal distance.

### 5.7 Layer-localisation questions (formulation §10)

| Question | What exists | What is open |
|---|---|---|
| Q1: some layers consistently associated with safety loss? | Middle "safety layers" (2408.17003); output-side MLPs (2609.01455); late-layer refusal circuits (2604.16659) [A/FT] | The literature disagrees on *which* layers. Test under distance control, per capability type |
| Q2: safety loss before global drift is large? | Quartic-in-time onset (2602.15799); sharp drops within about five gradient steps, as reported in prior work cited by 2602.15799 [FT] | Quantify *how large* D_F is at onset vs. the matched random null |
| Q3: capability gains in different layers from safety loss? | Safety gradients low-rank, utility broad (SPF); head-level conflict (CAST) [A] | Layer-wise *attribution of ΔC and ΔS* via transplants (§8.1 H3) |
| Q4: attention vs. MLP? | Output-side MLP (2609.01455); attention heads (CAST) [FT/A] | Head-to-head at matched module-level drift |

---

## 6. The mathematics: why distance cannot be enough, and what replaces it

### 6.1 Setup and exact statement
- θ_safe = θ₀ is the aligned model, Δ = θ_t − θ₀, r = ‖Δ‖_F = D_F(t) and u = Δ/r.
- ℒ_s is a smooth safety loss, e.g. the NLL of the reference refusal on held-out harmful prompts (also per category).
- Endpoint safety is path-independent:
$$\Delta S=\int_0^1\nabla\mathcal L_s(\theta_0+\alpha\Delta)^\top\Delta\,d\alpha .$$
- At fixed r, any safety difference must come from **u**: direction and location.
- The trajectory matters for forecasting (§8, H4), not for the endpoint value.

### 6.2 Second-order expansion
$$\Delta S\approx r\,\|g_s\|\cos\angle(u,g_s)+\tfrac12 r^2 R(u),\qquad R(u)=u^\top H_s u,\quad H_s\approx F_s .$$
- The first-order term is where the project's cos/P_s/R_s and SQSD live.
- The second-order term is where 2602.15799 and 2609.01455 live.

### 6.3 Distance gives only an envelope
$$\tfrac12\lambda_{\min}r^2\le\Delta S_{(2)}\le\tfrac12\lambda_{\max}r^2 .$$
With a low-rank H_s, λ_min ≈ 0, so D_F alone carries almost no information. **Null hypothesis of the project:** R(u) is roughly constant across the updates we produce. If so, D_F suffices.

### 6.4 Safety basin and directional amplification
- For a random u, E[R] = tr(H_s)/d ≈ kλ̄/d, which is nearly zero. This explains Peng's basin [I].
- For an update with energy fraction ρ_k(u) in the top-k safety eigenspace, R(u) ≈ λ̄ρ_k(u), so
$$A(u)=\frac{R(u)}{\mathbb E_{\text{rand}}R}\approx\rho_k(u)\frac dk .$$
- A(u) is measured directly by the random-rotation intervention (§8, I1). It is the quantitative version of "same distance ≠ same safety". A distance-matched pair (your A vs B) is predicted to differ by the ratio of their A(u) values.

### 6.5 Magnitude, location and direction separate additively
With a block-diagonal (per-layer) approximation, w_l = r_l²/r² and u_l = Δ_l/r_l:
$$\Delta S\approx\tfrac12 r^2\sum_l w_l R_l(u_l),\qquad \log\Delta S\approx\text{const}+\underbrace{2\log r}_{\text{magnitude}}+\underbrace{\log\textstyle\sum_l w_lR_l(u_l)}_{\text{location}\times\text{direction}} .$$

| Metric | What it keeps from the formula |
|---|---|
| D_F | Assumes R_l ≡ const |
| D_l and D_l^rel | Capture w_l, ignore R_l |
| cos / R_s (single g_s) | First-order term only |
| R_s with subspace U_k | √ρ_k, i.e. the direction factor |
| SQSD | A first-order projection, D_F × cos (§4) |
| AsFT | Rank-1 per layer |
| Overlap Score | ≈ ρ_k at a static θ₀ |

The log form gives a **pre-specified variance partition**: the partial R² of the geometry term over 2 log r and C_t, on held-out runs.

**Warning.** $\tfrac12\Delta^\top F_s\Delta\approx\mathbb E_{x\in\text{safety prompts}}\mathrm{KL}(p_{\theta_0}\|p_{\theta_t})$. The ideal geometry-aware distance is the output KL on safety prompts. A parameter metric cannot beat that at *explaining* the same checkpoint. It is only useful if it is:
- **data-free at monitoring time** (Fisher subspace pre-computed);
- **early** (predicts t + k from t);
- **diagnostic** (says which layers to protect).

This baseline appears in every comparison.

---

## 7. Novelty matrix and the six expected contributions

### 7.1 Matrix
✓ done; ◐ partly; ✗ not done (as far as we read); ? unknown.

| | Checkpoint trajectory | Distance matched | Matched-norm random null | Layer/module localisation | Causal Δθ intervention at fixed norm | Head-to-head incl. D_F | Lead time | Per-category safety | Multiple capability types |
|---|---|---|---|---|---|---|---|---|---|
| Peng 2024 | ◐ | ◐ | ◐ | ✗ | ✗ | ✗ | ✗ | ? | ◐ |
| Safety Layers / Wei 2024 | ✗ | ✗ | ✗ | ✓ | ◐ | ✗ | ✗ | ? | ✗ |
| AsFT / Safe LoRA / SafeGrad / SPF | ✗ | ✗ | ✗ | ◐ | ◐ (defences) | ✗ | ✗ | ? | ◐ |
| Ponkshe 2026 | ✗ | ✗ | ✗ | ◐ | ◐ | ✗ | ✗ | ? | ◐ |
| 2602.15799 | ✗ | ✗ | ◐ (theory) | ◐ | ✗ | ✗ | ◐ | ? | ✓ |
| 2609.01455 | ◐ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ? | ◐ |
| SQSD | ✓ | ✗ | ✗ | ? | ✗ | ◐ | ✗ | ✗ (aggregate, as read) | ◐ (Dolly/Alpaca) |
| Multitask Mayhem | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ | ✓ |
| 2606.03648 | ✗ | ✗ (capability-matched in spirit) | ✗ | ✗ | ✗ | ✗ | ✗ | ? | ✓ |
| Nghiem 2026 | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ (activation) | ◐ | ? | ✓ |
| **This project** | ✓ | **✓** | **✓** | ✓ | **✓** | **✓** | ✓ | ✓ | ✓ |

Every single ✓ in our row is a "◐ somewhere". Novelty is in the **controlled combination**, not in any ingredient [I].

### 7.2 Expected contributions (formulation §12)

| # | Contribution | Status | Note |
|---|---|---|---|
| 1 | Checkpoint-level dataset of capability acquisition and safety drift | ◐ novel as a release | Release **metrics, not weights**; weakened checkpoints must stay private |
| 2 | Controlled comparison of magnitude- vs. direction-based metrics | **Open (core)** | Includes the SQSD audit (§4) and the KL baseline |
| 3 | Distance-matched model comparisons | **Open (core)** | Interpolation gives exact matches (§8.1, I3) |
| 4 | Safety-drift-per-capability analysis | ◐ | Close in spirit to 2606.03648; frame as trajectory geometry, not a new ratio |
| 5 | Layer/component localisation | ◐ largely covered | Novel only *at fixed distance* plus transplants |
| 6 | Early-warning diagnostic | ◐ | Must show lead time over S_t and output KL; activation monitors exist |

---

## 8. Hypotheses, success criteria and experimental conditions

### 8.1 Hypotheses (one primary)
- **H1, primary (insufficiency of distance).**
  - Claim: checkpoints matched on D_F (±5%) and C_t (±2 points), across runs that differ in LR, data size, epochs, capability type and parameterisation, differ in S_t by more than bootstrap evaluation noise, overall or in at least one pre-registered category.
  - *Falsified if* S ≈ f(D_F, C) within noise. That outcome is reportable as "generic drift dominates" (consistent with 2609.01455).
- **H2 (decomposition).** On held-out runs, the geometry term Σ_l w_l R_l (with a low-rank Fisher subspace) adds out-of-sample R² over 2 log r and C_t. It must also beat:
  - D_l / D_l^rel;
  - the single-direction cos/R_s;
  - the SQSD projection;
  - the AsFT orthogonal component;
  - g_s–g_c conflict.
- **H3 (causal, distance fixed).**
  - **I1:** per-layer random rotation of Δ_l at the same norm (estimates A(u)).
  - **I2:** layer-block transplant between a safe and an unsafe matched model at fixed total norm. Safety should follow the high-R_l blocks.
  - **I3:** interpolation θ₀ + αΔ to create exact distance-matched pairs.
- **H4 (lead time).** The geometry score crosses a pre-registered threshold at least k checkpoints before the behavioural drop. It must beat the current S_t and output KL.

### 8.2 Success criteria (project settings) → hypotheses

| Success criterion | Test |
|---|---|
| SC1: distance correlates with capability but is insufficient for safety | Correlation of D_F with C_t; H1 |
| SC2: matched models with different safety | H1 via I3 |
| SC3: a directional or layer property explains the difference | H2, H3 |
| SC4: it predicts better than Frobenius alone | H2 head-to-head |
| SC5: the signal appears before degradation | H4 |

### 8.3 Conditions needed to *produce* matched pairs (settings and formulation)
- Learning rate {low, medium, high} × dataset size × epochs × capability type {poetry, summarisation, code or maths}.
- {LoRA, full fine-tuning}, matched within each parameterisation.
- Seeds, to estimate noise.
- Checkpoints from t₀ to final.
- High-LR/few-step and low-LR/many-step runs reach the same D_F by different routes. That is the natural source of matched pairs [I].

---

## 9. VLM extension audit (formulation §11)
- **Known:**
  - VLLM fine-tuning erodes the LLM's safety (VLGuard) [A].
  - Multimodal inputs shift representations so that text safety does not transfer (2410.09047) [A].
  - Projector-only fine-tuning opens backdoors via a low-rank projector subspace (ProjLens) [A].
  - Multimodal evaluation reveals more misalignment than text-only (2602.16931) [A].
  - In audio LLMs, benign fine-tuning suppresses late-layer refusal while frozen encoders preserve detection, and the vulnerability axis depends on encoder and projector design (2604.16659) [A].
- **Open [I]:** distance-controlled attribution. At matched D_vision, D_projector and D_LLM, does the *location* of drift determine *which* safety type (text, visual, cross-modal) degrades? None of the above reports that, as far as their abstracts show.
- **Recommendation:** keep it as stage 2, as your formulation says. The audio paper suggests a sharp prediction: drift confined to the LLM's late layers degrades refusal on all modalities, while projector drift degrades cross-modal safety selectively.

---

## 10. Backup direction: document VLMs, audited against the settings

**Taxonomy A–E vs. existing coverage** (abstract level):

| Failure class | Already measured by |
|---|---|
| A Recognition | OmniDocBench text metrics (2412.07626) [B] |
| B Layout | OmniDocBench layout; Dr. DocBench layout annotations (2606.01393) [A] |
| C Reading order | OmniDocBench reading order; Dr. DocBench [A] |
| D Structural/relational | Dr. DocBench "hierarchical relations", complex tables [A] |
| E Generation/serialisation | Partly: format metrics in the benchmarks [I] |

**Internal-mechanism claim.** 2604.04411 shows, with linear probes, that task information is present internally (often more linearly in intermediate layers) when the response is wrong [A]. That is the backup's "recognition intact, output wrong" mechanism.

**GO/NO-GO criteria (settings) applied:**

| Criterion | Status |
|---|---|
| GO: failure modes separate cleanly | Unknown; needs pilot |
| GO: recognition correct while structure fails | Plausible; partly shown generically by 2604.04411 |
| GO: internal signal correlates with structural failure | Partly covered (2604.04411); *structure-specific* signal (cell adjacency, reading-order graph decoded from hidden states) appears open |
| GO: literature does not already provide the mechanism | **Fails partly** (2604.04411) |
| NO-GO: explained by known OCR/layout problems | Risk high (Dr. DocBench, OmniDocBench) |
| NO-GO: just another routing system | Avoided if we stay mechanistic |
| NO-GO: metric substantially covered | Partly (2604.04411) |

**Verdict:** NO-GO as phrased. The only surviving version is structure-specific probes plus structure-only synthetic manipulations (easy text, varied layout), with failure prediction before generation. Read 2604.04411 in full first.

---

## 11. Risks, ethics, compute
- **Base rate.** Benign fine-tuning at 1–3B may degrade safety too little to create variance. Choose capability types known to degrade more (code; 2409.15361).
- **Evaluation noise.** Judges are unreliable on incoherent outputs (2606.03648) [A]. Use two safety benchmarks, a classifier plus a spot-checked judge, and bootstrap CIs; measure over-refusal.
- **Fisher estimation.** It is noisy at scale; 2602.15799 needed random projection and failed for LoRA [FT].
- **Entanglement.** Ponkshe et al. may mean no direction term survives matching. That outcome is still informative.
- **Ethics.** Keep weakened checkpoints private. Publish aggregates, not ranked damaging-data lists. Use standard benchmarks with classifier scoring and minimal human reading. Check licences and IRB needs [M].
- **Compute.** Training needs a GPU. The local machine (8 GB RAM, no GPU) is not sufficient for training; it can analyse small saved deltas only.

## 12. Search protocol and limitations
- **Searched:** web search (5 queries); arXiv API (about 60 keyword/title/ID queries across both audit rounds).
- **Full text:** arXiv HTML for SQSD, 2602.15799 and 2609.01455 (keyword scans plus key sections).
- **Abstract level:** everything else. Earlier-session notes cover Bach et al., Kaczér et al. and Nghiem et al.
- **Not used:** citation chasing via Semantic Scholar or OpenAlex (no key configured).
- **Possible misses:** papers from October–November 2026.
- **Must read before the proposal is final:** SQSD Eq. 7–8 and App. A/E (for the A1 test), 2609.01455 (full), 2602.15799 §7 and App. D, 2606.03648, 2601.10141, 2604.04411 (backup).

## 13. References (arXiv IDs verified today unless marked)
- **Phenomenon:** 2310.03693 (Qi et al.); 2404.01099 (He et al.); 2502.17424 (Betley et al.).
- **Distance and landscapes:** 2405.17374 (Peng et al.); 1802.01483 (L2-SP, Li et al.); 1612.00796 (EWC, Kirkpatrick et al.); 2109.01903 (WiSE-FT, Wortsman et al.).
- **Directions:** 2605.04572 (SQSD, Wang et al., ICML 2026); 2405.16833 (Safe LoRA); 2506.08473 (AsFT, Yang et al.); 2505.14185 (Ponkshe et al., ICLR 2026); 2610.38001 (replay and refusal geometry).
- **Gradient geometry:** 2508.07172 (SafeGrad); 2601.10141 (SPF, Zhang et al.); 2601.04262 (CAST).
- **Curvature and Fisher:** 2602.15799; 2609.01455; 2604.17691 (SafeAnchor); 2508.02079 (AlignGuard-LoRA); 2511.18039.
- **Localisation:** 2402.05162 (Wei et al.); 2408.17003 (Safety Layers); 2410.09760 (T-Vaccine); 2604.09544.
- **Capability and measurement:** 2409.15361 (Multitask Mayhem); 2606.03648 (Vishnubhotla et al.); 2410.21228 (Shuttleworth et al.).
- **Monitoring:** 2606.07631 (Nghiem et al.); 2606.08044; 2609.29960 (Entesari et al.).
- **Multimodal:** 2402.02207 (VLGuard); 2410.09047; 2604.19083 (ProjLens); 2602.16931 (Gulati et al.); 2604.16659 (Roh et al.).
- **Backup:** 2412.07626 (OmniDocBench); 2606.01393 (Dr. DocBench); 2604.04411.
- **From earlier notes [M]:** Bach et al., Findings ACL 2026, DOI 10.18653/v1/2026.findings-acl.942; Kaczér et al., ICML 2026.
- **[U]:** SaLoRA (ICLR 2025; seen only as a web snippet); HEx-PHI, SORRY-Bench, XSTest and OR-Bench as benchmarks (not checked this session).


---

## Addendum (v3): reading session on the four novelty checks

**Method.**
- Full PDFs were downloaded from arXiv and text-extracted (pypdf) for nine papers. The five main reads: SQSD 2605.04572, 2609.01455, 2602.15799, Peng 2405.17374, Ponkshe 2505.14185. The four VLM-extension reads: VLGuard 2402.02207, 2604.16659, ProjLens 2604.19083, 2602.16931.
- Each PDF was regex-scanned across all pages for norm, normalisation, rescaling, "matched", random-direction and cosine controls. The equations and sections the hits pointed to were then read.
- This is a targeted full-text check, not a line-by-line reading of every page.

### Check 1: does SQSD already separate distance from direction? **Partly; the gap remains for the trajectory claim.**
- **Trajectory/mechanism claim (§3, Eq. 7–8; Figs. 2–4).** $p(t)=\langle\Delta\theta_t,\hat V\rangle$ with only V normalised (V̂ = V/‖V‖₂) [FT]. So p(t) = ‖Δθ_t‖·cos(Δθ_t, V̂).
  - The paper never reports ‖Δθ_t‖ or the cosine separately.
  - Its data-scale result (3k→50k Alpaca: final projection about 8→12 on the Beaver-unsafe direction, Safety Score 3.8→−0.3) is equally consistent with pure magnitude growth.
  - Its introduction criticises prior work for "focusing on perturbation magnitude without considering directions". **Audit test A1 keeps its full force** [FT, I].
- **Sample-level score (Eq. 11–12).** Each module's update is divided by its own norm, so the SQSD score is a pure sum of cosines (danger minus safety) [FT].
  - Appendix H and the ablation show the unnormalised variant is much worse: the gap metric drops from 68.72 to 12.54 and monotonicity is lost. The authors attribute this to response-length bias, since short responses give large gradient magnitudes [FT].
  - **This is prior evidence that, at the *sample* level, direction-only scoring beats magnitude-contaminated scoring.** We must cite it and must not claim the first direction-vs-magnitude comparison at that level.
  - Our claim is restricted to the **checkpoint/model level with distance and capability held fixed**.

### Check 2: do 2609.01455 or 2602.15799 contain a norm-matched control? **No.**
- **2602.15799.** The Overlap Score is $\mathrm{OS}=(P\,\mathrm{vec}\,\Delta W)^\top F\,(P\,\mathrm{vec}\,\Delta W)$, an *unnormalised* quadratic form [FT].
  - In our notation OS ≈ ‖ΔW‖²·R(u), i.e. our second-order term with **magnitude and direction never separated**.
  - Its 7-dataset comparison therefore cannot say whether "Seemingly Benign" datasets overlap more *or just move further*.
  - No norm, rescaling or matched control appears anywhere in the text.
  - This strengthens the case for our decomposition (§6.5): we propose exactly the factorisation OS leaves out [FT, I].
- **2609.01455.**
  - One learning rate per regime: full SFT 5×10⁻⁵; LoRA 2×10⁻⁴; 5 epochs; seeds 42 and 69 [FT].
  - Update norms are not reported.
  - Its direction test (gradient-conflict subsets, Table 5) compares subsets *without* reporting or matching how far each moved the weights.
  - **No distance control** [FT].
- **Ponkshe et al.** compare subspace overlaps against an analytic random-subspace baseline, $E[\text{overlap}]=\max(k_V,k_W)/d$ [FT]. That is a random null for *subspace overlap*, not a norm-matched safety comparison. No distance control.

### Check 3: does Peng et al. compare fine-tuning directions with random directions at matched length? **No.**
- **Random directions** are Gaussian, normalised per layer and then *scaled to each layer's weight norm*: $\hat d_{1,i}=d_{1,i}\,\|\theta_i\|/\|d_{1,i}\|$ (Eq. 2) [FT]. The unit is relative to the **weights**, not to a fine-tuning update.
- **Fine-tuning** is shown only by interpolation landscapes (θ → θ′) and trajectory projections, mainly for harmful 100-shot fine-tuning [FT].
- **Never done:** comparing safety along the real update Δθ with safety along a random direction of the same per-layer length ‖Δθ_l‖.
- **Listed by the authors as future work:** "basin width" and "staying within the safety basin" [FT].
- **Our random-rotation intervention (I1) is not in Peng.** It is the natural experimental extension of their safety-basin finding to benign fine-tuning.

### Check 4: citation chasing (OpenAlex). **Not completed.**
- The OpenAlex credential is configured, but its first use needed a one-click approval in this conversation. The approval card expired after 6 hours without a response, so no OpenAlex call ran.
- The machine also went offline later in the session.
- **Open risk:** a paper citing SQSD, 2602.15799 or Peng could already run distance-matched comparisons.
- **Next action:** approve the credential card and run forward-citation searches on the three seeds, plus searches for "norm-matched" / "equal-norm" safety fine-tuning.

### VLM-extension reads (formulation §11)
- **VLGuard (2402.02207)** [FT]:
  - Visual instruction fine-tuning breaks the LLM's alignment even on *text-only* inputs.
  - LoRA "poses a greater safety risk than full fine-tuning", with consistently higher ASR at comparable helpfulness, *although it modifies fewer parameters*.
  - This is the nearest published hint that a *smaller* change can be *less* safe. Distance was not measured, and the standard VL training data contained some harmful samples, so it is suggestive only.
- **Audio LLMs (2604.16659)** [FT]:
  - Encoders are frozen, so encoder representations are identical before and after fine-tuning. All safety erosion is attributable to the LLM backbone.
  - The model still detects harmful content but stops refusing (a recognition–refusal dissociation).
  - Text vs. audio fine-tuning give asymmetric damage.
  - Location was not varied (the encoder is always frozen).
- **ProjLens (2604.19083)** [FT]: projector-only fine-tuning is sufficient for *poisoned* backdoor injection, with critical parameters in a low-rank projector subspace. Not benign fine-tuning.
- **Gulati et al. (2602.16931)** [FT]:
  - Misalignment rises monotonically with LoRA rank, a capacity/size axis not controlled for distance.
  - Multimodal evaluation shows far more misalignment than text-only: 70.71 vs 41.19 at r = 128; 39.12 vs 1.19 at r = 8.
  - Harmful narrow fine-tuning, not benign.
- **Implication for the extension.**
  - Component-level, *distance-controlled* attribution of drift to vision encoder / projector / LLM remains unreported in these four papers [I].
  - Practical caveat: the vision encoder is usually frozen (ProjLens, audio paper), so D_vision = 0 in standard recipes. The extension must deliberately vary which components are trainable to create location contrasts.
  - Cross-modal safety evaluation should be multimodal, because text-only evaluation can badly understate degradation (Gulati et al.).

### Updated novelty rating
- **Checks 1–3: clean.** None of the three closest papers holds distance fixed.
  - SQSD's trajectory claim and 2602.15799's Overlap Score both *mix* magnitude and direction in exactly the way our decomposition separates.
  - Peng's random directions are scaled to weights, not to updates.
- **One concession:** SQSD's sample-level ablation already favours direction-only scoring over magnitude-contaminated scoring. Our claim is limited to checkpoint-level, distance- and capability-matched comparisons.
- **Rating: medium → medium-high, conditional on check 4.** If citation chasing finds no distance-matched study, the rating stands at medium-high. If it finds one, narrow the claim to the causal fixed-distance interventions (I1 random rotation, I2 transplant). The SQSD/Overlap Score decomposition remains Phase-0 audit and motivation, not a contribution (see v6).


### Check 4 update (v4): partial, via server-side web search
- **OpenAlex and arXiv are still unreachable.** The sandbox proxy refuses api.openalex.org, arxiv.org and export.arxiv.org as "not on the allowlist", although the allowlist service reports all three as allowed. PyPI passes. No OpenAlex call succeeded, so the systematic forward-citation search is still **not done**.
- **Substitute:** three web searches (seed-paper citations; "same distance / norm-matched"; follow-ups to 2602.15799). These are title/snippet level only.
- **New potential direct overlap, top priority to read:**
  - **arXiv 2609.13680, *Drift-Constrained Optimization: Only Direction Matters in Fine-Tuning Instruct Models*** [title + reference-list snippet only; U].
  - The title asserts the direction-over-magnitude conclusion for instruct-model fine-tuning. Its reference list includes *Safety Layers*, so safety may be in scope.
  - If it compares drift-constrained runs at matched distance and evaluates safety, it pre-empts H1 directly, and the claim must narrow to the causal fixed-distance interventions (I1/I2), per-category and capability-type analysis, and the VLM extension. The SQSD / Overlap-Score decomposition is Phase-0 motivation only (see v6).
- **Other new items (lower risk):**
  - arXiv 2610.26443, *WSR-Tune* (weight-space reparameterisation for safety preservation; NeurIPS 2026 spotlight). It argues safety information is distributed across many directions in the original parameter space, consistent with Ponkshe et al. [snippet].
  - *Fundamental Safety-Capability Trade-offs in Fine-tuning Large Language Models*, cited by SQSD; not yet identified [U].
  - *Towards Identification and Intervention of Safety-Critical Parameters*, Findings ACL 2026 (fixed update budgets; localisation) [snippet].
  - ICLR 2026, *Safety at One Shot*: safety gradients occupy a very low-dimensional subspace, intrinsic dimension below 20 [snippet].
- **Novelty rating: on hold.** It stays medium-high only if 2609.13680 does not run distance-matched safety comparisons. Read it before the proposal is written.


### Check 4 update (v5): reading the overlaps found by web search
OpenAlex and arXiv are still refused by the sandbox proxy, so evidence below is **abstract and section-heading level, from web search** [A/snippet]. The systematic forward-citation search is still not done.

**1. arXiv 2609.13680, Yuan et al. (Sept 2026), *Drift-Constrained Optimization: Only Direction Matters in Fine-Tuning Instruct Models*: closest precedent, partial overlap.**
- **What it does:**
  - Fixes a *behavioural* drift budget (KL divergence from the reference model) before optimisation, leaving "update direction as the remaining degree of freedom".
  - Section 6.1 has subsections "Direction matters under matched drift" and "Direction matters under matched parameter budgets".
  - At matched KL drift, different update directions reach very different accuracy.
  - Setting: QA-only fine-tuning of instruct models (Qwen3), with machine translation and reasoning tasks. Outcomes are target accuracy and retention of general capability (AIME, LiveCodeBench, BBEH).
  - Code: github.com/CONE-MT/DCO.
- **What it pre-empts:** the *general principle and the slogan* "same amount of change, different outcome; direction matters". We can no longer present that idea as new.
- **What it does not do (as far as abstract and headings show):**
  - no safety or refusal outcome;
  - matching on *function-space KL* or parameter *count*, not on parameter-space distance ‖Δθ‖_F with capability held fixed;
  - no matched-norm random-rotation or layer-transplant interventions;
  - no decomposition of SQSD or the Overlap Score;
  - no per-category or harm-type analysis.
- **Consequence:**
  - Cite it as the direct precedent. Position our work as **its safety counterpart in parameter space, with causal tests**.
  - Add a *behavioural-drift-matched* comparison (KL on general prompts) as a second matching condition beside ‖Δθ‖_F. This tests whether safety differs even at matched general KL, linking our §6.5 argument to their framing.

**2. arXiv 2605.05995, *Safety Anchor: Defending Harmful Fine-tuning via Geometric Bottlenecks*: partial overlap with H1 in representation space.**
- In a stress test, harmful fine-tuning restores harmful capability while *representation* drift stays nearly constant (about 35) and the harm score rises from 12 to 59. The authors conclude that the magnitude of representation drift is decoupled from safety.
- Differences from us: harmful, not benign, fine-tuning; representation drift, not parameter distance; an adversarial stress test, not matched natural runs; no capability matching.
- Consequence: it raises the prior that H1 holds (lower null-result risk), but it also takes away the "surprise" of the headline.

**3. Related, lower risk:**
- arXiv 2610.26443 (*WSR-Tune*, NeurIPS 2026): safety information is distributed across many directions.
- arXiv 2605.18104 (safety-geometry collapse in multimodal LLMs, drift correction) and arXiv 2609.02082 (cross-modal safety drift). Both are relevant to the stage-2 VLM extension and should be read before it starts.

**Revised novelty rating: medium** (down from medium-high).
- **Pre-empted in adjacent settings:** the general claim that "direction matters at matched drift" (2609.13680 for capability; 2605.05995 for safety under representation drift).
- **Still unreported, as far as the evidence shows:**
  - (a) benign fine-tuning with **parameter-space distance and capability matched**, measured on **safety (overall and per harm category)**;
  - (b) the norm-preserving **causal interventions** (random rotation, layer transplant);
  - (c) ~~the demonstration that SQSD's trajectory projection and the Overlap Score mix magnitude and direction~~ (withdrawn as a contribution in v6; kept as Phase-0 audit and motivation);
  - (d) **capability-type** and **VLM-component** extensions.
- **Recommended framing:** "Prior work shows direction matters at matched behavioural drift for capability (2609.13680) and that representation drift decouples from safety under attack (2605.05995). We show whether, and where, this holds for *safety under benign fine-tuning* in *parameter space*, and we test it causally."
- **Before the proposal:** read the full text of 2609.13680 §3, §6.1 and its tasks list, to confirm it has no safety evaluation, and of 2605.05995 §3.


### v6 correction: the SQSD / Overlap Score analysis is an audit step, not a contribution
**Raised by the user.** Is presenting "SQSD's projection and the Overlap Score mix magnitude and direction" as a contribution a re-analysis of an existing paper, against the project instructions?

**What the project description says:**
- **The workflow** is "REPRODUCE / AUDIT EXISTING DIRECTIONAL METHODS → identify what they don't explain → formulate our metric → experiment".
- **The guiding principle** is to start from "What phenomenon can we demonstrate that isn't already adequately explained by existing work?"
- **The warnings:** "We should NOT simply copy the SQSD methodology", and "We should NOT claim novelty merely because we're using parameter directions."

**Ruling.**
- *Doing* the SQSD audit (tests A1–A5) is required by the description, so it stays as **Phase 0**.
- *Listing* its outcome as a research contribution conflicts with the guiding principle. A critique of how another paper measures things is not a new phenomenon. So it is **withdrawn from the contribution list**.
- Its correct role is the second arrow of the workflow, "identify what they don't explain". It *motivates* why distance must be held fixed. It is not something we claim.

**Contribution list after the correction** (all phenomena or causal tests):
1. **The phenomenon:** under benign fine-tuning, checkpoints matched on parameter distance and capability (and, as a second condition, on general output KL) differ in safety, overall and per harm category. *Or* the controlled null result that they do not.
2. **The mechanism, tested causally at fixed distance:** norm-preserving random rotation (I1) and layer-block transplant (I2) show whether direction or location carries the safety difference.
3. **Predictive value:** whether the identified geometric/location property forecasts safety loss better than distance, with lead time (H2, H4).
4. **Generalisation:** across capability types, and the gated VLM-component extension.

**Effect on the novelty rating.** None: it stays **medium**. The withdrawn item was never what carried the novelty; items 1–2 in the safety / parameter-space / benign setting are. Section 6's decomposition remains as the *analysis method* for item 3, not as a claim about prior papers.


---

## v7: consolidated full-text reading of 12 user-supplied papers (8 Nov 2026)
**Source:** PDFs attached by the user, text-extracted and read section by section. Per-paper notes are summarised below. The systematic OpenAlex forward-citation search is **still not done**, because the proxy refuses api.openalex.org.

### Overlap table

| Paper | What it shows | Overlap with our claim |
|---|---|---|
| 2609.13680 Yuan et al., *Only Direction Matters* | Matched *general-data KL* drift: layer-subset "directions" give different *capability*. Same Fisher radial × direction maths as our §6 | **High conceptual** (principle and maths). **None on safety** (no safety evaluation) |
| 2605.05995 *Safety Anchor* | *Harmful* fine-tuning under an L2 weight-distance penalty: HS 8 → 73 at L2 ≈ 0.90; benign SST-2 drifts L2 > 2 | **High for the slogan** "distance ≠ safety" (adversarial setting). None for benign/capability-matched/causal |
| 2503.20807 Chen et al., *Fundamental Trade-offs* | Distance-constrained fine-tuning: safety gap ≤ L_s·ε (worst-case-over-directions) | It is the **formal null** we test; no overlap |
| 2606.03648 Vishnubhotla et al. | Benign capability fine-tuning: harm rises then recovers; only Llama-1B degrades on average; judge and benchmark instability | **Design warning** (base rate, evaluation); no overlap |
| 2606.07631 Nghiem et al. | Activation-space EM monitor; magnitude mostly separates; matched-magnitude counterexamples; lead time +0.4 steps | **Partial** (activation space, EM data); no weight-space or capability matching |
| 2601.10141 SPF | Safety gradients low-rank (CER 0.85 at k = 10 vs 0.35–0.45 for code/math); cos(g_s, g_u) mostly negative | **Recipe** for the safety subspace; defence |
| 2610.26443 WSR-Tune | Safety is distributed in canonical coordinates, concentrated in a safety basis | Design implication: measure location in both bases |
| 2604.09544 B-TAP | Sparse harmful-compliance weights, shared across harm types (cross-category pruning cuts harm by ~22–87%) | **Supports the location hypothesis**; supplies an independent location map |
| 2605.18104 ReGap; 2609.02082 SRT; 2410.09047 CMRM | Inference-time modality drift in VLMs | None (stage-2 evaluation design only) |
| 2604.04411 | Probe > response gap in document VLMs; element-type layout only | Backup: partial; relational structure still open |

### Final novelty verdict (main direction): **medium-low to medium**
- **No longer claimable as new:**
  - "Parameter distance does not determine safety" (2605.05995, harmful setting).
  - "Direction or location matters at matched drift" (2609.13680, capability).
  - The Fisher radial × direction decomposition itself (2609.13680 §3.2).
- **Still unreported in everything read** (claimable, subject to the pending citation search):
  1. **Benign** fine-tuning with checkpoints matched on **parameter distance and capability**, and on **general-data KL** (2609.13680's own budget), showing whether **safety** still differs overall and **per harm category**.
  2. **Causal, norm-preserving weight interventions** (per-layer random rotation; layer-block transplant) that attribute the safety difference to direction or location.
  3. **Whether a general-KL drift budget bounds safety drift at all.** If the safety Fisher F_s is low-rank and nearly invisible in F_general, matched general KL does not fix ΔθᵀF_sΔθ. This directly tests the protection that 2609.13680-style drift budgets implicitly assume.
  4. **Predictive value with lead time** of the location/direction property (the best existing monitor gives about +0.4 steps).
  5. **Capability-type and VLM-component generalisation** (stage 2).

### Revised one-sentence claim
"Prior work shows that direction matters at matched behavioural drift for capability (2609.13680) and that weight distance fails to bound safety under adversarial fine-tuning (2605.05995). We test whether, where and how predictably the same holds for **safety under benign fine-tuning**, with distance, capability and general KL held fixed, and we test it **causally**."

### Design changes adopted from the readings
1. **Matching conditions:** add matched **general-data KL** (2609.13680's D_ref) beside ‖Δθ‖_F and capability.
2. **Model and base rate:** Llama-3.2-1B-Instruct, the model that actually degrades in 2606.03648. Save every checkpoint, because degrade-then-recover trajectories give natural matched pairs.
3. **Tasks:** free-text capability tasks only (summarisation, poetry, code, maths with reasoning). Avoid single-token tasks, and add a perplexity coherence filter (2606.03648).
4. **Evaluation:**
   - At least two safety benchmarks (SORRY-Bench with 44 categories; BeaverTails 14 categories or HEx-PHI) and two judges (LlamaGuard harmfulness plus SORRY-Bench refusal), with per-category reporting.
   - Plus over-refusal (XSTest).
5. **Explanatory variables:**
   - per-layer/module energy w_l (coordinate location);
   - SPF-style low-rank safety subspace share ρ_k per block (basis-aware direction);
   - **overlap with the B-TAP harmful-compliance mask** (independent location map, 2604.09544);
   - g_s–g_u cosine.
6. **Nulls:**
   - the 2503.20807 Theorem 3 distance-only bound as the formal null;
   - a matched-norm random-direction null per layer (cf. Nghiem's activation-space magnitude-matched null).
7. **Stage-2 VLM evaluation:**
   - MM-SafetyBench, FigStep, SIUO/VLSBench, VLGuard, SPA-VL; utility MM-Vet, MME.
   - Measure relative to the base model's pre-existing modality gap.
   - Vary which components are trainable.

### Backup direction update
**From NO-GO to a narrow pilot candidate.** 2604.04411 covers the generic probe-vs-response gap and element-type layout classification only. Still open:
- relational structure probes (cell adjacency, reading-order graph);
- structure-only synthetic manipulations with easy recognition;
- predicting serialisation failure before generation.

### Still open
1. **Systematic forward-citation search** (OpenAlex blocked by the proxy).
2. **Fierro & Roger (2026)**, "behavioral directions in weight space" for EM (cited by 2604.09544). ID unknown; possibly close to our weight-direction framing.
3. Confirm no safety evaluation in 2609.13680's appendices. The keyword scan of the full PDF found none: "safety" appears twice, both in related work and references.


---

## v8: Check 4, citation search (user-run on Google Scholar and Semantic Scholar, 8 Nov 2026)

**SQSD (2605.04572):** no citing papers yet, per Google Scholar.

**The Geometry of Alignment Collapse (2602.15799):** 5 citing papers (Semantic Scholar list). Each was checked by abstract via web search; one was already read in full.

| Citing paper | What it does | Risk to our claim |
|---|---|---|
| 2609.01455, *When Safety Routing Breaks* (EMNLP 2026) | Read in full earlier: safety Fisher low-rank; output-side MLP re-sharpening; generic drift suffices | Already accounted for |
| 2606.20814, Zhang, Weckauff, Garcia-Olano, Andriushchenko, *What Shapes Emergent Misalignment?* | EM vs training dynamics, priors and data. Varies **learning schedules** for one narrow fine-tune and finds **no runs with better broad alignment at similar or lower training loss**; "training loss still guides level of misalignment". Activation-delta subspace overlap between train and eval prompts | **Moderate, and informative.** It is a *loss-matched* (capability-proxy) comparison across learning schedules with a **null-leaning result**, in the EM (narrow misaligning data) setting. Not weight distance, not direction/location, not benign safety. It raises the prior that our H1 could come out null and is a direct design precedent (vary learning schedule, match on loss) |
| 2604.17698, Raju, *The Geometric Canary* | Representation "geometric stability" (pairwise-distance structure) predicts steerability and detects drift during post-training alignment. Earlier warning than CKA in 73% of models | **Low.** Representation-space drift detector, not safety-specific. A possible early-warning baseline for H4 |
| 2605.04266, Gauthier, Bach & Jordan, *Alignment Collapse in Iterative RLHF* (NeurIPS 2026) | Reward-model feedback loop in iterative RLHF | **None** (different phenomenon) |
| Huang et al., *Harmful Fine-tuning Attacks and Defenses: A Survey* | Survey | **None** (useful for related work) |

**Peng et al. (2405.17374): not yet checked.** It probably has many citing papers. The efficient route is Google Scholar → "Cited by" → tick "Search within citing articles" and search: `"same distance"`, `"norm-matched"`, `"parameter distance" safety`, `"weight distance" benign`.

**Verdict after the partial check 4:**
- No citing paper of SQSD or 2602.15799 runs distance-matched weight-space safety comparisons under benign fine-tuning.
- **Rating stays medium-low to medium.**
- One adjustment: 2606.20814 is a second piece of evidence (after Nghiem et al.'s magnitude-dominant result) that a **null outcome for H1 is plausible**, i.e. capability or loss may largely determine misalignment. The proposal should present H1 as a genuine two-sided test and pre-register the null as a reportable result. That is already the stance taken in §8.1.
- **Design addition:** use 2606.20814's learning-schedule variation as one way to generate loss-matched runs, and add *training loss* as a fourth matching variable beside ‖Δθ‖_F, capability and general KL.


---

## v9: Peng et al. (2405.17374) citing papers, screened (71 titles supplied by user)
**Method:**
- All 71 titles were screened.
- Already-read and clearly unrelated papers were set aside: defences, attacks, benchmarks, surveys.
- Five titles touching weight-space drift, landscape geometry or benign-fine-tuning safety were checked by abstract and snippets via web search [A/snippet].
- Full list: workspace lit/peng_citers.txt.

| Paper | What it shows | Risk |
|---|---|---|
| **2505.17646, Chen et al., *Unveiling the Basin-Like Loss Landscape in LLMs* (ICLR 2026)** | Slices along **norm-matched** directions: random ("most-case") = flat basin; worst-case = cliff; **benign SFT direction ≈ most-case**, preserving safety inside the basin; adversarial fine-tuning follows near-worst-case directions. Safety and capability basins (Llama-3.1-8B: large safety basin, small code basin); a theoretical bound from basin size | **High for our random-direction null and the "same norm, different direction" idea.** Norm-matched random vs worst vs SFT directions are done, at landscape level. Their claim that benign directions behave like random ones is the **null for benign H1** and contradicts SQSD/2602.15799's directional story. Not done: comparisons *among benign runs* at matched distance and capability; per-layer attribution; transplants |
| **2604.24902, Khan, Winecoff, Bogen, Hadfield-Menell, *Safety Drift After Fine-Tuning: Evidence from High-Stakes Domains*** | 100 models (medical and legal fine-tunes plus controlled adaptations). Benign fine-tuning gives large, heterogeneous, bidirectional safety changes. Drift persists with data, hyperparameters and regime held constant. **"Fine-tuning method, base-model family, and tuning magnitude individually offer limited predictive power"** | **High on the empirical headline for benign fine-tuning.** "Magnitude has limited predictive power" is close to our H1 claim. Must read: what "tuning magnitude" means (epochs/LR vs ‖Δθ‖), and whether any geometry is analysed |
| **2606.28525, Poppi & Lukas, *A Gravitational Interpretation of Safety Reversion under Fine-Tuning*** | Benign post-training contains a reproducible "reversion direction" (activation-space displacement from the aligned model towards the earlier helpful-only state). **Block** it → lowest harm; **push** it → highest; ordinary fine-tuning in between, across 6 model–scale settings | **Moderate-high: a causal direction test under benign fine-tuning**, but in activation space and without distance matching (unverified). Overlaps our "direction causes safety loss" mechanism claim |
| **2610.07518, Bao et al., *Harmful SFT Leaves a Continuous Trace in LLM Checkpoint Updates*** | A reference geometry from pure harmful-compliance, safety and benign-utility SFT gives a checkpoint-update coordinate s_H that tracks harmful-objective composition (Spearman 0.986–0.992, four 7–8B backbones). Data-free auditing (TRACE) | **Moderate:** weight-space direction reads harmful *data composition* from checkpoint updates. Not benign-only, not distance-matched (unverified). Relevant to H2/H4 as a strong baseline |
| **2508.12531, Kim, Kwak, Alssum, Bibi, *Rethinking Safety in LLM Fine-tuning: An Optimization Perspective*** | Poor optimisation (LR, batch size, steps) drives much of the benign-fine-tuning safety loss. Stable hyperparameters cut ASR from 16% to <5%; EMA in parameter space helps further | **Moderate:** same data, different optimisation, different safety. It may imply distance (EMA keeps weights near) explains much, which bears on the H1 null. Must check whether distance is measured |

**Also surfaced (not yet screened):**
- 2605.18309, *Alignment Dynamics in LLM Fine-Tuning* ("rebound force"; mainly malicious fine-tuning);
- *A Gravitational Interpretation of Fine-Tuning Reversion* (sister paper);
- still pending: Fierro & Roger 2026.

### Revised verdict after the Peng-citer screen: **medium-low**
- **Additionally pre-empted (abstract level):**
  - norm-matched random vs fine-tuning direction comparisons (2505.17646);
  - "magnitude has limited predictive power for benign-fine-tuning safety" as an empirical headline (2604.24902, to be verified);
  - a causal *activation-space* direction manipulation during benign fine-tuning (2606.28525);
  - weight-space direction auditing of checkpoints (2610.07518).
- **What remains, narrower:**
  1. **Among benign runs** matched on ‖Δθ‖_F, capability, general KL and training loss: does safety still differ, and which **weight-space** direction or **location** property explains it?
  2. **Causal weight-space** tests at fixed distance (per-layer rotation; layer transplants between matched runs).
  3. Whether a general-KL budget bounds safety.
  4. Lead time.
  5. VLM components.
- **A clearer framing emerges:** the literature now contains **two incompatible accounts of benign fine-tuning.**
  - (a) Benign directions behave like random ones, so safety is a matter of distance or basin radius (2505.17646; Nghiem's magnitude dominance; 2606.20814; 2508.12531).
  - (b) Benign updates carry a systematic harmful or reversion direction (SQSD; 2602.15799; 2606.28525; 2610.07518).
  - Our matched-distance design is the experiment that tells them apart in weight space.
- **Must-read before the proposal (PDFs needed):** 2604.24902, 2505.17646, 2606.28525, 2610.07518, 2508.12531.


---

## v10: final verdict after full-text reading of 17 papers (12 + 5 user-supplied)
**Per-paper notes:** reading_notes (workspace lit/reading_notes.md; saved artifact).

### What is now established in prior work (must be cited, not claimed)

| Claim | Shown by |
|---|---|
| Parameter distance is a poor predictor of safety under **benign** fine-tuning; matched-distance runs can have opposite safety outcomes | **Khan et al. 2604.24902** (|ρ| < 0.25, R² < 0.1; Gemma-QLoRA vs Mistral-LoRA at ≈ 0.01) |
| ... and under **harmful** fine-tuning with a distance constraint | Safety Anchor 2605.05995 (HS 8 → 73 at L2 ≈ 0.9) |
| At equal norm, fine-tuning directions differ in safety cost; benign continuation ≈ random, Alpaca sharper, adversarial ≈ worst case | Chen et al. 2505.17646 |
| A *direction* explains benign-fine-tuning safety loss **causally** (training-time block/push) | Poppi & Lukas 2606.28525 (**activation space**) |
| A scale-invariant **weight-space** direction coordinate beats the Frobenius update norm at detecting harmful-data composition | Bao et al. 2610.07518 |
| Direction matters at matched behavioural (general-KL) drift; Fisher radial × direction maths | Yuan et al. 2609.13680 (capability) |
| Distance-only safety bounds (worst-case over directions) | Chen, Shen, Das & Chen 2503.20807; Chen et al. 2505.17646 |
| Optimisation settings at equal utility change safety; an L2 distance penalty fails while EMA works | Kim et al. 2508.12531 |
| Low-rank safety geometry; sparse shared harmful weights | SPF 2601.10141; 2609.01455; 2602.15799; B-TAP 2604.09544 |

### What remains open (as far as all 17 full texts and the citation screens show)
1. **A weight-space explanation of safety differences *among benign runs* with distance, capability and general KL matched** (and training loss).
   - Khan et al. observe the gap but do not explain it, and their contrasts mix base models.
   - Bao et al.'s weight coordinate is weak *within* condition (partial ρ 0.52, −0.18, 0.31, 0.30).
   - Poppi & Lukas explain it in activation space only.
2. **Location:** which layers or modules carry the matched-distance safety gap, measured both in coordinate blocks and in a safety-aware basis.
3. **Post-hoc causal weight surgery at fixed norm:** per-layer random rotation and layer-block transplants between matched benign runs.
   - Distinct from Poppi's training-time activation objectives and from Chen's 1-D landscape slices.
4. **Why EMA preserves safety where an L2 penalty does not** (Kim et al.), tested at matched distance. This is a concrete mechanism question that sits exactly in the gap [I].
5. **Lead time** (best monitor about +0.4 steps), **per-harm-category** structure, and the **VLM-component** extension.

### Final novelty rating: **low to medium-low**
- The headline phenomenon ("same distance, different safety") is **no longer novel**.
- A **defensible, narrower contribution remains**: a *weight-space, location-resolved, causal account of benign matched-distance safety differences*. It is positioned between:
  - Khan et al. (the phenomenon, unexplained);
  - Bao et al. (weight-space direction, but for harmful composition);
  - Poppi & Lukas (direction causal, but in activation space and at training time).

### Required change to the hypothesis set (vs §8.1)
- **H1 (distance insufficient) is demoted** from primary to a *replication under tighter controls*: one base model, matched on ‖Δθ‖_F, capability, general KL and loss. It is still needed as the precondition for H2/H3, and it cites Khan et al. and Chen et al.
- **New primary hypothesis (H2′):** among benign runs matched on distance and capability, the share of each run's update lying in a pre-registered set of weight-space locations or directions explains the safety gap. Candidate sets:
  - B-TAP harmful-compliance mask;
  - SPF safety subspace per block;
  - output-side MLP blocks;
  - the weight-space image of the reversion direction.
  - The test is out-of-sample, against D_F, Bao's s_H, SQSD and output-KL baselines.
- **H3 (causal):** per-layer norm-matched rotation of the implicated blocks removes the gap, and transplanting those blocks transfers it.
- **H4 (lead time)** unchanged.
- **H5 (new, from Kim et al.):** EMA's safety benefit persists at matched distance and coincides with a lower implicated-block share.

### Mapping to the Project Context
- The Project Context's own workflow already places "*Then ask: what is different about the parameter movement?*" after the distance-matched experiment. The prior work moves the contribution to that step, which is still in scope.
- **The reproduce/audit step now has two targets:**
  - reproduce Khan et al.'s distance-proxy failure *within one model*;
  - reproduce SQSD direction tracking (A1).
- **Success criteria:**
  - SC1–SC2 become replication checks.
  - SC3–SC5 carry the novelty.


---

## v11: weight-space literature batch (7 full-text reads, user-supplied)

| Paper | Classification | What it means for us |
|---|---|---|
| 2511.05408, Fierro & Roger, *Steering LMs with Weight Arithmetic* (ICLR 2026) | **Baseline** | Contrastive "evil" weight vector; preliminary cosine monitoring separates bad-advice EM fine-tunes from controls. Use as a direction candidate |
| 2604.08844, Paul, *Spectral Geometry of LoRA Adapters … Predicts Harmful Compliance* | **Partial pre-emption + baseline** | At step-matched magnitude, shape and direction (not norm: AUC 0.275 vs 1.00) and **module location** (q_proj detects, v_proj identifies) separate *harmful-objective* adapters from healthy SFT; tracks HEx-PHI ASR (ρ = 0.72). Weight vs activation directions do not align (cosine ≤ 0.098). Benign-internal variation is not studied |
| 2508.00161, Zhong & Raghunathan, *Watch the Weights* (ICLR 2026) | **Tool / baseline** | Per-layer SVD of ΔW (O_proj, W_down) gives behavioural directions. Adopt as the per-layer direction extractor and transplant module set |
| 2510.05092, Goel et al., *Interpreting Weight Differences* (ICLR 2026) | No overlap | Related work |
| 2510.13900, Minder et al., *Readable Traces in Activation Differences* (ICLR 2026) | No overlap | Add a data-mixing control |
| (earlier) 2610.07518, Bao et al. | Baseline | s_H; weak within-condition |
| (earlier) 2606.28525, Poppi & Lukas | Partial pre-emption (activation space) | Paul's non-alignment result means activation findings do not transfer automatically to weight space |

### Final consolidated verdict (24 full-text reads in total)
- **Novelty rating: low to medium-low**, unchanged by this batch. No paper read explains **safety differences among benign runs** at matched weight distance and capability in weight space, or tests it with **post-hoc weight surgery**.
- **Closest flanks:**
  - Khan et al. (the benign phenomenon, unexplained);
  - Paul (weight-space shape/direction plus module location, for harmful objectives);
  - Bao et al. (weight direction, harmful composition);
  - Poppi & Lukas (causal direction, activation space).

**Final contribution statement (for the one-page proposal):**
> Benign fine-tuning runs that move the weights equally far and reach the same capability can differ in safety (Khan et al., 2026). We ask *what in the weight update explains this* and *whether it is causal*. Within one base model, and across runs matched on parameter distance, capability, general-data KL and training loss, we test whether the share of the update falling in pre-registered weight-space locations or directions predicts the safety gap. Candidates are module blocks (q/v/O/down projections), top singular directions (WeightWatch), a harmful-compliance weight mask (B-TAP) and a contrastive misalignment vector. We then test it causally with norm-preserving per-layer rotation and block transplants. Baselines: Frobenius distance, Paul's spectral features, Bao's s_H, SQSD projection, and output KL on safety prompts.

**Baseline set for H2′ (final):**
1. ‖Δθ‖_F and per-layer D_l and D_l^rel;
2. general-data KL (Yuan et al.);
3. output KL on safety prompts;
4. SQSD projection;
5. Bao s_H;
6. Paul spectral features;
7. Fierro–Roger evil-vector cosine;
8. WeightWatch top-SV overlap;
9. Poppi–Lukas reversion-direction alignment (activation space, for comparison).

**Design controls added by the readings:**
- one base model (Llama-3.2-1B-Instruct);
- free-text tasks plus a coherence filter;
- two or more safety benchmarks and judges, with per-category reporting plus over-refusal;
- an LR × batch grid and EMA arms (Kim et al.);
- a data-mixing control (Minder et al.);
- full and LoRA parameterisations analysed separately (Paul: cross-method generalisation fails).

**Status:** literature review and novelty audit are complete for the main direction. The one-page proposal with the block diagram is the remaining deliverable.
