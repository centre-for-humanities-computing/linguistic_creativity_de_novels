# %% [markdown]
# # Forest plot of the GAMM results
# Canon - non-canon difference per feature in SD units (level_effects.R), grouped into distinctive and
# non-distinctive features (classifier) and feature families (gamm_tables.py order).
# Filled point: level difference significant (Holm, GAMM); open: not.
# Right column: trajectory differs (difference smooth significant, Holm).

# %%
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from feature_labels import LABELS

OUTPUT_DIR = Path.cwd() / "output"
FIGS_DIR = Path.cwd() / "figs"
FIGS_DIR.mkdir(exist_ok=True)
ALPHA = 0.05

eff = pd.read_csv(OUTPUT_DIR / "gamm_level_effects.csv")
pat = pd.read_csv(OUTPUT_DIR / "gamm_patterns.csv")      # order, families, distinctive, p-values
d = pat.merge(eff, on="variable")


def plain(label):
    return label.replace("\\ ", " ").replace("--", "–").replace("\\textit{dass}", "dass")


# %%
# build the rows top to bottom: block header, family header, features
rows = []        # (kind, text, record)
for flag, name in [(True, "Distinctive"), (False, "Non-distinctive")]:
    rows.append(("block", name, None))
    sub = d[d["distinctive"] == flag]
    sizes = sub["group_key"].value_counts()
    last = None
    for _, r in sub.iterrows():
        if sizes[r["group_key"]] > 1 and r["fam_plain"] != last:
            rows.append(("family", plain(r["fam_plain"]), None))
        last = r["fam_plain"]
        rows.append(("feature", plain(LABELS.get(r["variable"], r["variable"])), r))

n = len(rows)
fig, ax = plt.subplots(figsize=(8, 0.26 * n + 1))
ax.axvline(0, color="black", lw=0.8, ls=":")
xmax = d["hi"].abs().max() * 1.05
traj_x = xmax * 1.25
for i, (kind, text, r) in enumerate(rows):
    y = n - i
    if kind == "block":
        ax.text(-xmax * 1.02, y, text, ha="right", va="center", fontsize=10, fontweight="bold")
        continue
    if kind == "family":
        ax.text(-xmax * 1.02, y, text, ha="right", va="center", fontsize=9, style="italic")
        continue
    indent = "    " if r["fam_plain"] != plain(LABELS.get(r["variable"], r["variable"])) else ""
    ax.text(-xmax * 1.02, y, indent + text, ha="right", va="center", fontsize=9)
    sig = r["p_group_adj"] < ALPHA
    ax.plot([r["lo"], r["hi"]], [y, y], color="grey", lw=1.2)
    ax.plot(r["effect"], y, "o", ms=6, color="black", mfc="black" if sig else "white")
    if r["p_diff_adj"] < ALPHA:
        ax.plot(traj_x, y, "s", ms=6, color="#d62728")

ax.text(traj_x, n + 1, "trajectory\ndiffers", ha="center", va="bottom", fontsize=8)
ax.set_xlim(-xmax, traj_x + xmax * 0.15)
ax.set_ylim(0.3, n + 1.8)
ax.set_yticks([])
ax.set_xticks([t for t in ax.get_xticks() if -xmax <= t <= xmax])
ax.set_xlabel("canon − non-canon (SD units, averaged 1790–1920)")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig(FIGS_DIR / "gamm_effects.png", dpi=300, facecolor="white", bbox_inches="tight")
fig.savefig(FIGS_DIR / "gamm_effects.pdf", facecolor="white", bbox_inches="tight")
plt.show()
