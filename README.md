# Training-time vs. decode-time constraint enforcement for generative ASQP

Code, data, per-run logs and a verification script for the paper
*Training Time versus Decode Time Constraint Enforcement in Generative Aspect Sentiment Quad Prediction*.

## Layout

```
notebooks/absa_constraint_kaggle.ipynb   full experiment: lambda selection, 2x2 main grid, decoding ablation
src/absa_core.py                         core module embedded in the notebook (data, checker, FSA, VAT, eval)
data/rest15/, data/rest16/               ASQP train/dev/test files used in the paper
data/download.py                         checks the data files against their SHA-256 digests
data/splits/*_train_subsets.json         training-subset indices for every (fraction, seed) cell
scripts/verify_paper_numbers.py          recomputes the paper's numbers from results/ (243 checks)
scripts/fsa_coverage.py                  FSA gold coverage and the unreachable gold quads (Sec. IV-B)
scripts/make_figures.py                  regenerates Figs. 1-4 from results/
scripts/export_splits.py                 regenerates data/splits from the notebook's subset() rule
results/t5-small/                        per-run CSV logs exactly as written by the notebook
results/fsa_coverage.json                output of fsa_coverage.py
figures/                                 Figs. 1-4 as used in the paper
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/verify_paper_numbers.py        # CPU, seconds; exits 0 when all checks pass
python scripts/make_figures.py results/t5-small figures
python data/download.py                       # data integrity check
python scripts/fsa_coverage.py                # CPU, a few minutes; downloads the t5-small tokenizer
```

To rerun the experiments, open the notebook on Kaggle with a T4 GPU and internet enabled and run all
cells. It resumes from the CSVs if a session times out. The full study took 13.2 GPU-hours on one T4.

## Result files (`results/t5-small/`)

| file | rows | content |
|---|---|---|
| `results_main.csv` | 320 | 2 datasets x 4 fractions x 5 seeds x {plain, VAT} x {free, constrained} x {dev, test} |
| `results_history.csv` | 637 | per-epoch NLL, raw VAT penalty, dev F1 and dev violations for all 80 runs |
| `results_lam.csv` | 9 | lambda grid {0.1, 0.5, 1.0} x 3 seeds, Rest15 25%, dev only |
| `selected_lambda.json` | | the selected lambda (0.1) |
| `results_decode_ablation.csv` | 30 | Rest15 100%, 5 seeds x {plain, VAT} x {schema-only, span-only, consistency-only} |
| `summary_test.csv`, `violation_taxonomy_plain_free.csv` | | aggregates written by the notebook's last cell |

Notes:
- Violation columns are counts per split; the paper divides by the number of test sentences
  (537 Rest15, 544 Rest16) and multiplies by 100.
- The ablation retrains each model with the same seed (epoch counts match the main grid) and logs
  `train_seconds = -1`; its free and full-FSA baselines come from `results_main.csv`.
- The `consistency-only` ablation rows are not used in the paper. In that mode the opinion field
  admits no token (NULL is banned and no span trie is built), so every output is malformed and F1 is 0.
- The 10% cells are genuine floor effects: free decoding yields almost no parseable output and
  constrained decoding yields one wrong quad per sentence (`n_pred` equals the number of sentences).
- Raw model predictions were not saved.
- `src/absa_core.py` is the code that produced the logs, with two behaviour-neutral edits: seven
  unreachable lines after `return` in `QuadConstraint._input_spans` were removed, and the
  contraction-aware scorer of Sec. VII-C was added behind `CANON_CONTRACTIONS` (default `False`,
  which reproduces the logged scores).

## Data

ASQP Rest15/Rest16 (Zhang et al., EMNLP 2021), built on the SemEval-2015/2016 restaurant reviews
(Pontiki et al.). Please cite the original dataset papers when using them.

## Citation

If you use this code, please cite the paper (proceedings reference to be added).

## License

Code: MIT (see `LICENSE`). The ASQP data files keep the terms of their original releases.
