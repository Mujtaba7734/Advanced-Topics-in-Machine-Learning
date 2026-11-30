# Report figure data

`build_report_figures.py` renders the report plots from these compact CSVs and
the existing `evidence/tables` files. Run it from `Assignment-3/Report` with
`python build_report_figures.py` to refresh the figures without rerunning any
training or evaluation.

The compact training and token-trace CSVs were extracted from saved results in
commit `d0dc785a073c1705ee2c816957e69d15ea6bfde4` of
`Mujtaba7734/Advanced-Topics-in-Machine-Learning`:

- `task1_training_curve.csv`: `results/task1/summary/training_log.csv`, columns
  `method`, `update`, `sft_loss`, and `penalty`.
- `task2_training_curve.csv`: `results/task2/5db9313b93ea20612b4c/training_logs.json`,
  columns `update`, `stage`, and `loss`.
- `task2_development_curve.csv`: the twelve `dev-*.json` files in that Task 2
  run, preserving caption loss, correct-image reference NLL, and swap penalty.
- `task3_mathvista_425_response_0.csv`: the `c` and `v` token arrays of
  MathVista question `425`, response `0`, from
  `results/task3/c560cf7ec89cd9c6b42d644b4e88f07121c7c1a645665d5365dd5dff36e38cf9/exports/mathvista/examples.json`.

`python build_report_figures.py --prepare-from PATH` recreates these compact
CSVs when the downloaded source files are named as expected by the script.
The report uses only the single response `425/0`; the original three-response
`task3_mathvista_token_trajectories.png` remains in `evidence/figures`.
