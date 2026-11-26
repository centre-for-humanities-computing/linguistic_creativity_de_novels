# %% [markdown]
# # Novelty, transience and resonance per text
# A text's stylistic profile = its textual features (same as the classifier, without CEFR),
# each turned into normal scores (rank-based, robust to skew and outliers).
#   novelty    = mean distance to texts from the WINDOW years BEFORE it   (how new it was)
#   transience = mean distance to texts from the WINDOW years AFTER it    (how unlike later texts)
#   resonance  = novelty - transience  (new, and later texts look more like it: trendsetting)
# Texts by the same author and texts from the same year are left out of both comparisons.
# Texts with fewer than MIN_TEXTS texts in a window get NaN (edges of the period).
# Output: output/novelty_scores.csv, analysed with novelty_gamm.R.

# %%
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm

PATH_DATA = "data/sunset_metadata_1119.csv"
PATH_LABELS = "data/canon_labels.csv"
OUTPUT_DIR = Path.cwd() / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

WINDOW = 20          # years before / after
MIN_TEXTS = 30       # minimum number of texts in a window

src = open("rf_classifier.py").read()
FEATURES = [f for f in eval(src.split("\nFEATURES = ")[1].split("]")[0] + "]") if f != "cefr"]

# %%
# same sample as gamm_analyses.ipynb
df = pd.read_csv(PATH_DATA)
df = df[df["std_mdd"].notna() & (df["word_count_sunset"] >= 500) & (df["text_length"] >= 500)
        & (df["filename"] != "kretzer_timpe_1888.txt") & df["year_approx"].notna()].copy()
df = df.merge(pd.read_csv(PATH_LABELS)[["filename", "canon_binary"]], on="filename", how="left")
df = df.reset_index(drop=True)

# rank-based normal scores per feature (missing -> 0 = the median)
Z = df[FEATURES].rank(pct=True)
Z = Z.apply(lambda c: norm.ppf((c * len(c) - 0.5) / len(c)))
Z = Z.fillna(0).to_numpy(dtype=float)
print(f"{len(df)} texts, {len(FEATURES)} features")

# %%
year = df["year_approx"].to_numpy()
author = df["gnd"].to_numpy()
nov = np.full(len(df), np.nan)
tra = np.full(len(df), np.nan)
n_before = np.zeros(len(df), dtype=int)
n_after = np.zeros(len(df), dtype=int)

for i in range(len(df)):
    other = author != author[i]
    before = other & (year < year[i]) & (year >= year[i] - WINDOW)
    after = other & (year > year[i]) & (year <= year[i] + WINDOW)
    n_before[i], n_after[i] = before.sum(), after.sum()
    if n_before[i] >= MIN_TEXTS:
        nov[i] = np.linalg.norm(Z[before] - Z[i], axis=1).mean()
    if n_after[i] >= MIN_TEXTS:
        tra[i] = np.linalg.norm(Z[after] - Z[i], axis=1).mean()

df["novelty"], df["transience"] = nov, tra
df["resonance"] = df["novelty"] - df["transience"]
df["n_before"], df["n_after"] = n_before, n_after

out = df[["filename", "gnd", "year_approx", "canon_binary", "novelty", "transience", "resonance",
          "n_before", "n_after"]]
out.to_csv(OUTPUT_DIR / "novelty_scores.csv", index=False)
print(out[["novelty", "transience", "resonance"]].describe().round(3))
print(out.groupby("canon_binary")[["novelty", "transience", "resonance"]].mean().round(3))
