# PA4 report

`main.tex` is the editable NeurIPS report. It follows PA3's abstract, introduction, common setup, task sections, results and analysis, and conclusion. Pages 1–8 are main content. References and the appendix follow.

Compile from this folder with `latexmk -pdf main.tex` or run `pdflatex main.tex`, `bibtex main`, and then `pdflatex main.tex` twice. In Overleaf, set `main.tex` as the main document.

## Evidence and reproduction

Run `python build_evidence.py` and `python build_supplement.py` with Matplotlib installed. These scripts regenerate tables and PDF/PNG figures from preserved files. The original summary and collection manifest are under `evidence/source`. The matching raw files are under `evidence/source/kaggle`. The supplement checks each recovered file's size and SHA-256 against the collection manifest and writes the exact local inventory to `evidence/tables/recovered_files.csv`. The larger saved manifest remains in `evidence/tables/saved_output_inventory.csv`. Downloaded files came from the [Kaggle continuation output](https://www.kaggle.com/code/mujtabayaseen/atml-pa4-two-gpu-continuation/output) and the existing version 3 snapshot of the same intervention decision.

| Task | Included evidence |
| --- | --- |
| 1 | All 18 condition summaries and raw JSON outputs, both perplexity suites, HellaSwag scores and candidate data, paired intervals, packed size, timing, sensitivity, sparsity and bit assignments |
| 2A | All 36 attention benchmark conditions, timing samples, memory and numerical checks, backend selections and unsupported backend messages |
| 2B | All 42 final MQAR summaries, seed and distance CSVs, 42 training histories, operator inference sweep, frozen development-set decision |
| 2C | All 1,080 retrieval results, six-policy summary, paired intervals, packing and unpacking benchmarks, and source for the saved cache runner |
| 3 | The original 320-row prefix aggregate, selected raw prefix and alignment examples, all four training summaries and merge checks, all 2,400 EOS-aware runs, 120 fixed-length diagnostics, and 600 standalone evaluations |

The six INT4 examples in the main report are the zero-distractor, index-00 case at each nominal length and evidence position. The outcomes come directly from the raw exports. The full per-case CSV also includes the actual encoded length, packed and live bytes, correctness, answer NLL, KL, and timing. Synthetic packing numbers use a separate benchmark.

The mean Task 3 speed ratio is the recorded target-only elapsed time divided by speculative elapsed time for each request. The case CSV also includes each method's tokens per second and output length. Training elapsed times are the saved run totals. A full training-cost breakdown would require separately recorded time for all rollout preparation and merging.

## Open evidence items

- The project README records the 100,000-trial Markov test outcome. The original joint sequence counts and exact negative-control p-value were not located. The saved 2,000-trial smoke JSON is included separately.
- Merge validation is available for all four adapters. A separately timed unmerged adapter was not located.
- The target and speculative prefix banks appear in the saved aggregate and example files. A completed test of the two prefix laws was not located.
- The report keeps the recorded INT4 results and the accompanying raw runner source. The report describes the observed gap and its unresolved cause.

