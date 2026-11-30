# ATML PA3 figures and numerical tables

The `.tex` files are `booktabs` tabular fragments. Extract the `evidence` folder next to `main.tex`. Add `\input{evidence/tables/task1_benchmarks}` inside a table float and write your caption and analysis. For a wide table, wrap the input in `\resizebox{\linewidth}{!}{...}`. For figures, use paths such as `\includegraphics[width=\linewidth]{evidence/figures/task1_training.pdf}`. The PA2 sample places compact tables near the relevant comparison and moves detailed breakdowns and aligned examples to lettered appendices.

Source commit: [d0dc785a073c1705ee2c816957e69d15ea6bfde4](https://github.com/Mujtaba7734/Advanced-Topics-in-Machine-Learning/tree/d0dc785a073c1705ee2c816957e69d15ea6bfde4/Assignment-3/results). Keep captions and interpretations in your own words under the PA3 instructions.

## Task 1

| Evidence | Files in this pack | Reading notes |
| --- | --- | --- |
| Seven-condition comparison | `task1_benchmarks.tex`, `task1_benchmark_details.csv`, `task1_gsm8k_generation.tex` | Scores are percentages and parentheses are changes from base in percentage points. The split sizes are GSM8K 1,319, HellaSwag 10,042, BoolQ 3,270 and ARC-Easy 2,376. GSM8K extraction counts use the evaluator's invalid marker. Truncation flags are a lower bound based on retokenized output text. |
| Training and penalty | `task1_training.pdf`, `task1_regularization.tex` | The curves use a trailing 50-update mean within contiguous logged segments. Full FT has records for updates 1–312 and 938–1,250. The shaded interval marks absent Full FT logs, and the vertical line marks the evaluated midpoint. |
| Resources | `task1_resources.tex`, `task1_resource_details.csv` | GPU 0 is from the published resource CSV and GPU 1 is the peak allocated memory in available update logs. Checkpoint means the final inference artifact. The raw CSV also gives projected OPLoRA size, basis overhead and L2-SP reference transfer. |
| Geometry and probes | `task1_diagnostics.tex` | Each activation mean uses 32 questions for its benchmark, per condition and layer. |
| Responses | `task1_annotation_template.csv`, `task1_all_168_responses.csv` | The 42 annotation rows are the published blank template. The prompt ID and format align responses from different conditions. |

## Task 2

| Evidence | Files in this pack | Reading notes |
| --- | --- | --- |
| Learning curves | `task2_learning_curves.png` | Run-generated export with stage boundaries at 2,250 and 3,750 updates. |
| Image controls | `task2_ground_test.tex`, `task2_natural_test.tex` and corresponding `_paired.tex` and `_partner.tex` files | Grounding uses 64 pairs and exact match. Natural VQA uses 96 pairs and soft-consensus scores. The condition-wise score and rate columns are percentages. Paired advantages are correct minus complementary for accuracy and timing, and complementary minus correct for reference NLL. The intervals are pair-bootstrap intervals. The full JSON preserves condition-wise intervals and type-specific diagnostics. |
| Resources | `task2_resources.tex`, `task2_parameters.tex`, `task2_stage_smoke.tex` | Main-run training time and GPU peaks are available in aggregate. The stage table uses smoke measurements with the official microbatch and accumulation. |
| Aligned examples | `task2_ground_test_examples.csv`, `task2_natural_test_examples.csv`, `task2_ground-*.jpg` | The published qualitative examples are the first four sorted pair IDs per question type. Match rows by pair ID and original image ID. The JPG suffix follows image order in the published HTML. Natural VQA’s published HTML contains the matched image pairs. |

## Task 3

| Evidence | Files in this pack | Reading notes |
| --- | --- | --- |
| Sampling and selection | `task3_accuracy_cost.pdf`, `task3_*_n32.tex`, `task3_*_summary.csv`, `task3_*_failure_decomposition.png` | Each dataset has 800 held-out questions and ten nested candidate orders. Compact curves show a subset of selectors. Full budget-by-method CSVs and question-bootstrap intervals include all published selectors. Offline cost is mean consumed generated tokens. |
| Signal and fusion | `task3_*_signals.tex`, `task3_mathvista_fusion_ablation.png`, `task3_mathvista_token_trajectories.png`, `task3_mathvista_token_associations.csv` | Quartiles and within-question associations use the 32-rollout pools. |
| Live inference | `task3_live.tex`, `task3_revision.tex`, `task3_live_paired_intervals.csv` | Timings and token counts are means per question. Extraction is a selected-answer rate and truncation is a generation-call rate. The first parallel generation is shared with refinement. There are 250 unique calls and 300 strategy-accounted calls across 50 questions. |
| Adaptive inference | `task3_*_adaptive.tex`, `task3_*_stops.tex`, `task3_*_stopping_distribution.png`, `task3_*_policies.json` | The agreement policy uses a sentinel gamma of -1. Histograms count question-order instances and sum to 8,000 per policy. The fixed comparator is self-consistency at the nearest published budget by mean tokens. |
| Aligned cases | `task3_*_cases.json`, `task3_live_examples.json` | Cases retain question IDs, ordered rollout IDs, extracted answers and outcome flags. The compact live file retains generated text. The pinned results branch has the complete offline candidate texts and selection rules. |

## Build script

`build_evidence.py` uses pandas, NumPy and Matplotlib. In the staged inputs, the Task 2 and Task 3 run directories are flattened under `task2` and `task3`. The compact training CSV retains loss, displacement, timing and memory fields from the published Task 1 training log, and the GSM8K generation CSV contains counts from the seven per-example evaluation JSON files. The compact case JSON files omit offline generation text and live token ID arrays to keep lookups manageable. Original exports are linked at the source commit above.
