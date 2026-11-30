# How to build your one-page proposal (2-hour plan)

## Part 1: What a block diagram is
A block diagram is a **map of your method**:
- **Boxes** are the steps or components ("what happens").
- **Arrows** show what flows from one step to the next ("what gets passed on": models, scores, data).

It is not a results figure and not a neural-network drawing. A reader should understand your project's pipeline in about 10 seconds, without reading the text.

**Rules of thumb**
1. 5–7 main boxes, flowing **left to right** (or top to bottom).
2. Each box gets a **short title** (verb + object, e.g. "Diagnose each model") plus at most 2–3 short bullet lines.
3. **Label the arrows** with what moves along them ("fine-tuned models", "profiles", "repair results").
4. Use **two colours** only: one for parts that already exist or that you reproduce (e.g. grey), one for *your* contribution (e.g. blue). Add a tiny legend.
5. Side checks (like a causal test) go in a smaller box attached with a dashed arrow.
6. It must stay readable when printed at half a page width (font ≥ 9 pt in the exported image).

**Tools (pick one, don't switch):** diagrams.net / draw.io (free, in the browser; File → Export as PNG at 300 dpi), PowerPoint or Google Slides shapes, or TikZ if you're writing in LaTeX already.

## Part 2: The diagram for YOUR project (sketch this first on paper)
```
[1 Aligned model + benign task data]
        │ "start"
        ▼
[2 Benign fine-tuning: several runs (seeds, learning rates, tasks)]
        │ "fine-tuned models that lost safety"
        ▼
[3 Diagnose each run: recognition score P, refusal-writing score D, behaviour]
        │ "internal profile per run"            ┄┄► [side box: causal check, restore activations]
        ▼
[4 Competing repairs (same budget, same repair data): attention adapter | MLP adapter | mixed]
        │ "which repair worked best, per run"
        ▼
[5 Selector: profile → predicted best repair]
        │ "predicted repair"
        ▼
[6 Evaluate on HELD-OUT runs: safety, capability, over-refusal
   vs best fixed repair, behaviour-only selector, SLDR placement, random]
```
- **Colour:** boxes 1–2 grey (standard practice); boxes 3–6 and the side box blue (your work).
- **Optional:** a thin grey "Phase 0: reproduce Weng's scores and benign safety loss" strip under box 1–2.
- **Caption (one sentence):** "Figure 1: Pipeline. Benign fine-tuning runs are diagnosed internally; the diagnosis is used to select among competing targeted repairs, evaluated on held-out runs."

## Part 3: The project description (≈450–550 words next to the diagram)
Use these headings. Word budgets are rough.

**Title** (≤15 words). It should state the question, e.g. "Can internal diagnosis predict which safety repair works after benign fine-tuning?"

**1. Problem and motivation (60–80 words)**
- Sentence 1: what goes wrong. Fine-tuning safe LLMs on harmless tasks weakens their safety.
- Sentence 2: why current fixes are unsatisfying. Each repair method is applied the same way to every model.
- Sentence 3: your angle. Look inside the model to choose the repair.

**2. Related work and gap (80–100 words).** Name 4–5 papers, one clause each, ending with the gap:
- Weng et al. 2026 (recognition vs refusal-writing measurements);
- SafeMERGE and SLDR (repair placed by a diagnosis, but one repair type; SLDR on malicious fine-tuning, diagnosis made before fine-tuning);
- Kabir & Tiganj 2026 (equally unsafe models differ internally, across harmful attack methods);
- SafeTune 2026 (asks "which repair to run?" but answers by access and cost, not by diagnosis);
- **Gap sentence:** "No work tests whether a per-model internal profile after *benign* fine-tuning predicts which of several competing repairs works best."

**3. Research question and hypotheses (60–80 words)**
- RQ: one sentence (the title as a question).
- H1: equally unsafe runs show different internal profiles.
- H2: the profile predicts the best repair better than the best fixed repair and a behaviour-only selector.
- Go/no-go: fixed repairs must differ by more than seed-to-seed noise. Otherwise there is nothing to predict.

**4. Method (100–130 words).** One bullet per diagram box, using the **same words as the boxes**:
- model and tasks;
- how the runs vary;
- the diagnostics;
- the three repairs at equal budget;
- the selector;
- the causal check.

**5. Evaluation (60–80 words)**
- **Metrics:** harmful compliance (harm gap), over-refusal (XSTest), task capability.
- **Baselines:** best fixed repair, behaviour-only selector, SLDR, random placement.
- **Protocol:** held-out runs and several seeds.

**6. Expected contributions (40–60 words).** 2–3 bullets, phrased as things you **test**, not things you assume. Do not claim that probes or targeted repair are new.

**7. Team split and timeline (40–60 words)**
- Member 1: fine-tuning runs and evaluation.
- Member 2: diagnostics and causal check.
- Member 3: repairs and selector.
- Plus 3–4 milestones with weeks.

## Part 4: Two-hour schedule
| Time | Task |
|---|---|
| 0:00–0:15 | Sketch the diagram on paper from Part 2; decide the box wording |
| 0:15–0:45 | Draw it in one tool; export PNG at 300 dpi |
| 0:45–1:35 | Write sections 1–7 (fill each heading with its bullets first, then turn them into sentences) |
| 1:35–1:50 | Put diagram + text on one page (diagram top or left, ~40% of the page); trim to fit |
| 1:50–2:00 | Run the checklist below |

## Part 5: Final checklist
- [ ] Fits on **one page** at a readable font size (≥10 pt text, diagram text ≥9 pt).
- [ ] Every diagram box appears as a bullet in the Method section, with the same words.
- [ ] Arrows are labelled; there is a legend for the two colours; there is a one-sentence caption.
- [ ] The gap sentence is explicit and cites the closest papers (SLDR, Kabir & Tiganj, SafeTune).
- [ ] Contributions are phrased as tests; no "first ever" claims.
- [ ] Each team member has algorithmic/implementation work (course requirement).
- [ ] The go/no-go condition is stated.
- [ ] The course's required format (template, font, length) has been checked.
