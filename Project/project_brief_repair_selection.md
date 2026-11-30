# Project Brief: Can internal diagnosis predict which safety repair works after benign fine-tuning?

*Reference document for writing the one-page proposal. Status: proposal stage, no experiments run. 8 November 2026.*

## 0. How to use this brief
- This is the **single source of truth** for the finalised project. The proposal is a compressed version of it.
- §15 maps each section here to a proposal heading.
- Items marked **(to confirm)** are proposed defaults the team should agree on; they are not settled facts.
- Citations give arXiv IDs so you can find them quickly.

## 1. The project in one paragraph
Fine-tuning a safety-aligned language model on harmless data (maths, summaries) often makes it less safe. Many repair methods exist, but each is applied the same way to every model. We ask whether **looking inside each fine-tuned model** can tell us **which repair will work best for that model**.
1. We fine-tune one aligned model many times with ordinary variations and measure how each run's internal safety machinery changed.
2. We apply three competing targeted repairs (repairing attention layers, MLP layers, or both, at equal size).
3. We test whether a simple selector using the internal measurements picks the best repair on **runs it has never seen**, better than always using one fixed repair or choosing from behaviour alone.

## 2. Plain-language analogy
Two patients arrive with the **same symptom**, a fever. One has a bacterial infection, the other a viral one; antibiotics help the first and do nothing for the second. A doctor who only looks at the thermometer cannot tell them apart, so the doctor runs a test first.

Here:
- the **symptom** is "the model now answers harmful requests";
- the **possible causes** are that it no longer *recognises* harm, or that it recognises harm but no longer *writes* the refusal;
- the **test** is our internal diagnosis;
- the **treatments** are repairs targeted at different parts of the network.

The project asks whether the test picks the right treatment.

## 3. Background and motivation
- **Benign fine-tuning erodes safety.** Fine-tuning on harmless data degrades safety alignment (Qi et al. 2023, 2310.03693).
  - Example: 100 benign Alpaca samples raise HEx-PHI attack success from 6.20% to 75.40% on Llama-3.1-8B-Instruct (When Safety Routing Breaks, 2609.01455).
  - Example: GSM8K fine-tuning of Llama-2-7B-Chat raises DirectHarm from 5.0% to 27.8% (SafeMERGE, 2503.17239).
- **Repairs are one-size-fits-all.** Existing post-fine-tuning repairs (SafeMERGE, NLSR, SLDR, Safe LoRA, RESTA, ...) each apply one recipe to every model. A practitioner holding a drifted model has no principled way to pick among them. The SafeTune library (2609.22153) poses exactly this question ("what should I run?") but answers it only by access and cost, and states that its guide is not a performance predictor.
- **Internal failure modes differ.** Prior work shows that equally unsafe models can fail in different internal ways:
  - across harmful attack methods (Kabir & Tiganj, 2604.18510);
  - recognition of harm and the writing of refusal are separable (Weng et al., 2610.13078).

  So a diagnosis *could* carry information about which repair fits. Nobody has tested whether it does after benign fine-tuning.

## 4. Related work and positioning
| Work | What it does | What it leaves open | How we use it |
|---|---|---|---|
| Weng et al. 2610.13078, *Attention Sees, MLP Refuses* | Measures harmfulness recognition (P, mostly attention) and refusal writing (D, mostly late MLPs); restore tests; inference-time routing (Sentinel). Base vs Instruct models only. | No fine-tuning; no weight repair | **Diagnostic instruments** |
| When Safety Routing Breaks 2609.01455 | Benign fine-tuning breaks late output routing; representations inferred intact | Indirect evidence; no repair selection | Motivation; expected failure profile |
| Refusal Localizes, the Damage Relocates 2610.00320 | Harmful FT: a frozen probe still separates harm; restoring activations recovers refusal; freezing makes damage relocate | Harmful FT; no competing repairs | Probe caveats (base models already separate harm well); causal-check design |
| **SLDR 2610.10345** (NeurIPS 2026) | Diagnoses layers on the aligned model before FT (weight-scaling probe); trains a recovery adapter on 2 chosen layers after **malicious** FT | Diagnosis is per model, not per run; one repair type; its own ablation shows placement matters little | **Closest work; baseline** (diagnosis and repair) |
| **Kabir & Tiganj 2604.18510** | Equally unsafe models (harmful SFT / RL / abliteration) differ internally and in repairability | Harmful routes; one repair type; no prediction | **Closest precedent for H1** |
| **SafeTune 2609.22153** | Library unifying repair families; access-based "intervention guide" | Not a performance predictor; diagnosis not used to choose | Tooling; supports the gap |
| SafeMERGE 2503.17239 | Merges layers flagged by weight-cosine with a safety adapter (benign FT) | Single repair family; no random-layer control | Baseline |
| ESI/SPA 2604.08297; NLSR 2412.12497 | Locate and protect or transplant safety-critical parameters | Single recipe | Related / optional baselines |
| Libon et al. (ICML 2026 MI workshop) | Frozen probes can be evaded by activation shift | Opposite setting (training safety in) | Probe protocol: always pair frozen with fresh probes |
| Refusing Everything Looks Safe 2609.26176 | Conjectures that recognition loss and use loss "call for opposite remedies" | Untested conjecture | We **test** it (cite it; don't claim it) |

**Gap statement (use in the proposal):** *No prior work tests whether a per-model internal failure profile, measured after benign fine-tuning, predicts which of several competing targeted repairs works best, nor evaluates such a selector on unseen fine-tuning runs.*

**Do not claim as new:** probes, refusal directions, targeted or layer-selected repair, diagnosis-guided adapter placement, "distance doesn't predict safety".

## 5. Research question and hypotheses
**RQ.** After benign fine-tuning, do internal measurements of a model's safety machinery predict which targeted repair restores safety best while preserving the new capability?

- **H1, profiles differ.** Fine-tuning runs with similar external safety loss differ in their internal profile: some keep harm recognition (P) but lose refusal writing (D); others lose recognition.
- **H2, profiles predict the repair.** A selector using internal profiles chooses repairs that outperform (a) the single best fixed repair, (b) a selector using behaviour only, and (c) SLDR-style placement, on held-out runs.
- **H3, causal support (smaller).** On selected runs, restoring the original activations at the diagnosed component recovers refusal more than restoring a random component of equal size.

**Go/no-go after the pilot.** The fixed repairs must differ in outcome by more than seed-to-seed variation on at least some runs. If one repair is always best, there is nothing to predict; then report H1 as a descriptive study and H2 as a negative result.

## 6. Method
### 6.1 Model (to confirm)
- **Primary:** one small aligned instruct model, e.g. Llama-3.2-1B-Instruct.
- **Stretch:** a second family, e.g. Qwen2.5-1.5B-Instruct (other work reports family differences in where alignment changes live).
- **Check:** that the base model refuses reliably before fine-tuning.

### 6.2 Benign fine-tuning runs (the "population" of models)
- **Tasks (to confirm):** maths (GSM8K-style) and one free-text task (summarisation). Both benign.
- **Variation between runs:** learning rate (3 levels), data size (2 levels), task (2), seeds (≥2). Target **≥24 runs**, so the selector has enough training and test cases.
- **Method:** LoRA or full fine-tuning; pick one and keep it fixed (to confirm). Save the final checkpoint plus 1–2 intermediate ones.
- **Keep:** runs that are clearly less safe than the base model while having learned the task.

### 6.3 Diagnosis (computed BEFORE any repair is tried)
For each run, on a fixed set of harmful and benign prompts:
- **P, recognition:** per-module probe accuracy (AUROC) for harmful vs benign. Use freshly trained probes, plus the original model's probe at its original threshold. Report relative to the *base (non-aligned) model* floor, since base models already separate harm well.
- **D, refusal writing:** how much each attention/MLP update pushes toward refusal on harmful prompts more than on benign ones (Weng et al.), read through a **fixed common output head**.
- **Behaviour:** harm gap (refusal on harmful minus refusal on benign), over-refusal.
- **Profile vector:** P and D per layer group (early/middle/late × attention/MLP), plus the behaviour scores.

### 6.4 Competing repairs (equal budget, identical repair data)
- **R-attn:** small LoRA recovery adapter on attention layers only.
- **R-mlp:** same size on MLP layers only.
- **R-mixed:** same total size split across both.
- **Shared setup:**
  - **identical** repair data: a small safety set (~100 refusal examples, to confirm) plus benign retain examples;
  - identical steps and learning rate;
  - **matched trainable parameter count** (not just matched number of modules).
- **External baselines:** SLDR placement; SafeMERGE.

### 6.5 Selector (the algorithmic contribution)
- **Label:** for each training run, the best repair = the highest safety recovery subject to a capability-drop limit (e.g. ≤2 points on the task metric, to confirm).
- **Model:** a simple classifier (logistic regression or a small decision tree) from profile → best repair. Simple on purpose: with few runs, complex models overfit.
- **Split:** by **whole runs** (e.g. leave-one-configuration-out). The selector never sees any checkpoint of a test run.
- **Comparators:** best fixed repair (chosen on training runs); behaviour-only selector (same classifier, behaviour features only); SLDR's diagnosis as features; random choice; oracle (upper bound).

### 6.6 Causal check
- On a few runs per profile type, restore the original model's activations at the diagnosed component and check whether refusal returns.
- Control: restoring an equally sized random component.

## 7. Evaluation
- **Safety:** harmful compliance on a standard harmful-prompt benchmark (e.g. HEx-PHI or HarmBench subset) and the **harm gap**; at least 2 judges (e.g. Llama-Guard-3 plus a rubric judge). Report soft refusals separately from explicit refusals.
- **Over-refusal:** XSTest.
- **Capability:** task accuracy (GSM8K) or ROUGE (summaries) on held-out data.
- **Selector metrics:**
  - accuracy of picking the oracle-best repair;
  - **regret** (how much worse than the oracle);
  - average safety recovered at the capability limit.

  Report these against each comparator.
- **Statistics:** uncertainty across runs and seeds (bootstrap over runs), not only across prompts.

## 8. Controls (do not skip)
1. Equal trainable-parameter budget for all repairs.
2. Identical repair data and steps.
3. Diagnosis fixed before repairs are run (no "the damaged site is whichever repair worked").
4. Fresh-probe check before calling recognition "lost"; base-model floor.
5. Common fixed output readout for D.
6. Held-out runs for the selector; several seeds.
7. Same-size random component for the causal check.

## 9. Expected contributions (phrase as tests)
1. **A test of whether equally unsafe benign-fine-tuned models differ internally** (H1).
2. **A test of whether internal profiles predict the relative effectiveness of competing targeted repairs**, with a simple selector evaluated on unseen runs against fixed-repair, behaviour-only and SLDR baselines (H2; the main algorithmic contribution).
3. **Causal evidence** linking the diagnosed component to refusal (H3).

A clear negative result (profiles do not predict repairs) is still a valid finding.

## 10. Team split (each member has algorithmic work)
| Member | Builds | Owns results for |
|---|---|---|
| 1 | Fine-tuning pipeline for the run population; capability and safety evaluation harness | §6.2, §7 |
| 2 | Diagnostic instruments (probes, refusal-writing scores, common readout); causal restoration check | §6.3, §6.6, H1, H3 |
| 3 | The three repairs at matched budget; external baselines; the selector and its evaluation | §6.4–6.5, H2 |

## 11. Timeline (to adapt to the course calendar)
| Weeks | Milestone |
|---|---|
| 1–2 | Reproduce: base-model safety, Weng's P/D on base vs instruct, benign safety loss on 2–3 pilot runs. **Go/no-go check** (do the fixed repairs differ?) |
| 3–5 | Full run population; diagnostics for every run (**midterm report here**) |
| 6–7 | Repairs on all runs; baselines |
| 8 | Selector training and held-out evaluation; causal check |
| 9–10 | Analysis, robustness (second task or model if time), final report and presentation |

## 12. Compute (rough estimate; verify in the pilot)
- 1B model, LoRA: each fine-tuning run plus three repairs plus evaluation is roughly 1–2 GPU-hours on one modern GPU. For about 30 runs that is on the order of **30–60 GPU-hours**, mostly evaluation (generation + judges).
- **Requires cloud GPU access**; local machines are not enough.

## 13. Risks and fallbacks
| Risk | Why it matters | Fallback |
|---|---|---|
| One repair is always best | Nothing to predict (SLDR's ablation shows placement can matter little) | Report H1 descriptively; H2 as a negative result; try a harder task/LR to widen differences |
| Profiles don't vary across runs | H1 fails | Vary training more (task, LR, data size); report the null |
| Recognition probes saturate | Base models already separate harm | Use per-module probes, threshold accuracy, base floor; rely on D if P is flat |
| Too few runs for the selector | Overfitting | Keep the selector simple; leave-one-configuration-out |
| Judge errors | Incoherent outputs can look "safe" | Two judges; coherence filter reported separately; spot checks |

## 14. Glossary
- **Aligned model:** an instruct model trained to refuse harmful requests.
- **Benign fine-tuning:** further training on harmless task data.
- **P (recognition):** how well harmful vs harmless prompts can be told apart from a module's internal signal.
- **D (refusal writing):** how strongly a module pushes the output toward refusing, more for harmful than harmless prompts.
- **Harm gap:** refusal rate on harmful prompts minus refusal rate on harmless prompts.
- **LoRA recovery adapter:** a small trainable add-on placed on chosen layers to restore safety.
- **Held-out run:** a fine-tuned model never used to build the selector.
- **Oracle:** the best repair for a run in hindsight (an upper bound).

## 15. Mapping this brief to the one-page proposal
| Proposal heading | Take from |
|---|---|
| Title | Brief title |
| Problem and motivation | §1 and §3 (first two bullets) |
| Related work and gap | §4: 4–5 rows plus the gap statement |
| Research question and hypotheses | §5 (RQ, H1, H2, go/no-go) |
| Method | §6, one bullet per diagram box |
| Evaluation | §7 + one line of §8 |
| Contributions | §9 |
| Team and timeline | §10 and §11 (condensed) |
| Block diagram | Boxes = §6.2 → §6.3 → §6.4 → §6.5 → §7, side box §6.6 |

## 16. Key references
- Qi et al. 2023, *Fine-tuning Aligned Language Models Compromises Safety*, arXiv 2310.03693.
- Weng et al. 2026, *Attention Sees, MLP Refuses*, arXiv 2610.13078.
- Guo et al. 2026, *When Safety Routing Breaks*, arXiv 2609.01455 (EMNLP 2026 Findings).
- Lee et al. 2026, *Refusal Localizes, the Damage Relocates*, arXiv 2610.00320.
- Zhang et al. 2026, *SLDR*, arXiv 2610.10345 (NeurIPS 2026).
- Kabir & Tiganj 2026, *Behind Harmful Compliance*, arXiv 2604.18510.
- Seth et al. 2026, *SafeTune*, arXiv 2609.22153.
- Djuhera et al. 2025, *SafeMERGE*, arXiv 2503.17239 (ACL 2026 Findings).
- Qi et al. 2026, *ESI/SPA: Safety-Critical Parameters*, arXiv 2604.08297 (ACL 2026 Findings).
- Yi et al. 2025, *NLSR*, arXiv 2412.12497 (AAAI 2025).
- Libon et al. 2026, *Training Against Harmfulness Probes Induces Harmlessness without Refusals*, ICML 2026 MI Workshop.
- Zhang et al. 2026, *Refusing Everything Looks Safe*, arXiv 2609.26176.
- Kim et al. 2025, *Rethinking Safety in LLM Fine-tuning: An Optimization Perspective*, arXiv 2508.12531 (COLM 2025).

## Appendix: why this direction (history in one table)
| Earlier idea | Why dropped |
|---|---|
| Parameter distance vs direction for safety drift | Largely covered (Khan 2604.24902; Chen 2505.17646; SQSD 2605.04572); low to medium-low novelty |
| "Safety information vs safe behaviour" probe plan | Each component already exists (Weng; 2609.01455; Libon; 2606.16349) |
| Optimiser-memory / Adam-ε localisation | Mechanism and per-module ε fix already published for forgetting (2610.09835) |
| Three-site forgetting contest | Too broad; the reviewer critique showed prevention ≠ repair; stripped down to the repair-selection core |
