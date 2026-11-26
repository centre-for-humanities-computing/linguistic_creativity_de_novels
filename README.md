# Linguistic creativity over time: canonical vs. non-canonical German prose

Data: `data/sunset_metadata_1119.csv` (texts, textual features, canon proxies).
Run everything from this folder; outputs go to `output/`, figures to `figs/`.

| Step | Script | What it does |
|---|---|---|
| 1 | `rf_classifier.py` | Sweeps the canon threshold *n* (author mentioned by ≥ *n* proxies), picks the best by ROC-AUC, then fits the final random forest with permutation importance (single features and correlated feature families) |
| 2 | `count_canon.py` | Canon table for the paper and `data/canon_labels.csv` (per-text canon label for the GAMMs); set `THRESHOLD` to the chosen *n* |
| 3 | `plot_importance.py` | Importance plots from the step 1 results |
| 4 | `feature_correlations.py` | Feature correlation heatmap |
| 5 | `gamm_analyses.ipynb` (R) | GAMM per feature: canon vs. non-canon trajectories over time |
| 6 | `lag_analysis.R` | First-mover test: lag between canon and non-canon slopes, on the saved GAMMs |
| 7 | `gap_analysis.R` | Canon − non-canon gap at fixed years (95% intervals), on the saved GAMMs |
| 8 | `gamm_tables.py` | GAMM summary table, pattern matrices (distinctive × diachronic pattern) and gap table |
| 9 | `novelty.py` | Per-text novelty, transience and resonance (stylistic distance to the previous / next 20 years) |
| 10 | `novelty_gamm.R` | GAMMs: canon vs. non-canon in novelty, transience, resonance |

Shared code: `combined_canons.py` (proxy lists, proxy count), `feature_labels.py` (readable names).

Install: `pip install -r requirements.txt`; R packages are listed in `requirements.txt`.
