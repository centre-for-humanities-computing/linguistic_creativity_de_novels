# %% [markdown]
# # Permutation importance plot (final model)
# Reads the CSVs written by rf_classifier.py and plots mean +- SD over folds:
# left = feature families (correlated features shuffled together), right = single features.

# %%
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from feature_labels import FAMILY_NAMES, LABELS

OUTPUT_DIR = Path.cwd() / "output"
FIGS_DIR = Path.cwd() / "figs"
FIGS_DIR.mkdir(exist_ok=True)
TOP_SINGLE = 15          # number of single features shown


def plain(label):
    """LaTeX label -> matplotlib text."""
    return label.replace("\\ ", " ").replace("--", "–").replace("\\textit{dass}", "dass")


groups = pd.read_csv(OUTPUT_DIR / "feature_groups.csv")
members = groups.groupby("group", sort=False)["feature"].apply(list).to_dict()
fam = pd.read_csv(OUTPUT_DIR / "rf_group_importance_best.csv")
single = pd.read_csv(OUTPUT_DIR / "rf_feature_importance_best.csv")


def family_label(group):
    cols = members[group]
    if len(cols) == 1:
        return plain(LABELS.get(cols[0], cols[0])), False
    name = next((FAMILY_NAMES[c] for c in cols if c in FAMILY_NAMES), cols[0])
    return f"{name} ({len(cols)})", True


# %%
def dotplot(ax, df, labels, bold, title, fontsize=8):
    df = df.sort_values("importance_mean").reset_index(drop=True)
    y = range(len(df))
    ax.errorbar(df["importance_mean"], y, xerr=df["importance_std"], fmt="o", color="black",
                ecolor="grey", elinewidth=1, capsize=2, ms=4)
    ax.axvline(0, color="black", lw=0.8, ls=":")
    ax.set_yticks(list(y), [labels[f] for f in df["feature"]], fontsize=fontsize)
    for tick, f in zip(ax.get_yticklabels(), df["feature"]):
        if bold.get(f):
            tick.set_fontweight("bold")
    ax.set_xlabel("drop in ROC-AUC when shuffled", fontsize=fontsize + 1)
    ax.tick_params(axis="x", labelsize=fontsize)
    ax.set_title(title, fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


fam_labels, fam_bold = {}, {}
for g in fam["feature"]:
    fam_labels[g], fam_bold[g] = family_label(g)
single_top = single.nlargest(TOP_SINGLE, "importance_mean")
single_labels = {f: plain(LABELS.get(f, f)) for f in single_top["feature"]}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5.5), sharex=True)
dotplot(ax1, fam, fam_labels, fam_bold, "Feature families (bold: several features)")
dotplot(ax2, single_top, single_labels, {}, f"Single features (top {TOP_SINGLE})")
fig.tight_layout()
fig.savefig(FIGS_DIR / "rf_importance.png", dpi=300, facecolor="white")
fig.savefig(FIGS_DIR / "rf_importance.pdf", facecolor="white")
plt.show()

# %%
# families only (main-text version)
fig, ax = plt.subplots(figsize=(10, 6))
dotplot(ax, fam, fam_labels, fam_bold, "", fontsize=12)
fig.tight_layout()
fig.savefig(FIGS_DIR / "rf_importance_families.png", dpi=300, facecolor="white")
fig.savefig(FIGS_DIR / "rf_importance_families.pdf", facecolor="white")
plt.show()
