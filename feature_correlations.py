# %% [markdown]
# # Feature correlations (lower triangle)
# Spearman correlations between the textual features used in rf_classifier.py, ordered by the
# same data-driven families (|rho| >= GROUP_CORR, average linkage) and with family boundaries drawn.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

from feature_labels import FAMILY_NAMES, LABELS

PATH_DATA = "data/sunset_metadata_1119.csv"
FIGS_DIR = Path.cwd() / "figs"
FIGS_DIR.mkdir(exist_ok=True)
GROUP_CORR = 0.7          # same cut as in rf_classifier.py
MIN_WORDS = 500

# numeric features of the classifier (cefr is categorical, text length is excluded)
src = open("rf_classifier.py").read()
FEATURES = eval(src.split("\nFEATURES = ")[1].split("]")[0] + "]")
NUM = [f for f in FEATURES if f != "cefr"]


def plain(label):
    """LaTeX label -> matplotlib text."""
    return (label.replace("\\ ", " ").replace("--", "–")
            .replace("\\textit{dass}", "dass"))


# %%
df = pd.read_csv(PATH_DATA)
df = df[df["wiener_sachtext_formel_variants_a"].notna()]
df = df[df["word_count_sunset"] >= MIN_WORDS]

rho = df[NUM].corr(method="spearman")

# order features by the clustering, so families sit next to each other
dist = 1 - rho.abs().values.copy()
np.fill_diagonal(dist, 0)
Z = linkage(squareform(dist, checks=False), "average")
order = [NUM[i] for i in leaves_list(Z)]
families = dict(zip(NUM, fcluster(Z, t=1 - GROUP_CORR, criterion="distance")))
rho = rho.loc[order, order]

# %%
n = len(order)
mask = np.triu(np.ones((n, n), dtype=bool))          # hide upper triangle + diagonal
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(np.ma.masked_array(rho.values, mask), cmap="RdBu_r", vmin=-1, vmax=1)

labels = [plain(LABELS.get(f, f)) for f in order]
ax.set_xticks(range(n), labels, rotation=90, fontsize=7)
ax.set_yticks(range(n), labels, fontsize=7)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

# outline each multi-feature family as a triangle block, with its name
start = 0
for i in range(1, n + 1):
    if i == n or families[order[i]] != families[order[start]]:
        if i - start > 1:
            a, b = start - 0.5, i - 0.5
            ax.plot([a, a, b, a], [a, b, b, a], color="black", lw=1)
            members = order[start:i]
            name = next((FAMILY_NAMES[c] for c in members if c in FAMILY_NAMES), "")
            ax.text(b + 0.3, (a + b) / 2, name, fontsize=7, va="center", style="italic")
        start = i

cb = fig.colorbar(im, ax=ax, shrink=0.6)
cb.set_label("Spearman $\\rho$")
fig.tight_layout()
fig.savefig(FIGS_DIR / "feature_correlations.png", dpi=300, facecolor="white")
fig.savefig(FIGS_DIR / "feature_correlations.pdf", facecolor="white")
plt.show()
