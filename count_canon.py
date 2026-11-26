# %% [markdown]
# # Canon counts for the paper table
# How many authors/texts each source type covers, and how many texts are canon at the chosen
# threshold (same filtering and proxy count as rf_classifier.py). Prints a LaTeX table.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from combined_canons import COUNT_PROXIES, REGISTRIES, WIKI_BINARIES, compute_proxy_count

PATH_DATA = "data/sunset_metadata_1119.csv"
OUTPUT_DIR = Path.cwd() / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
PATH_OUT_TEX = OUTPUT_DIR / "canon_counts_table.tex"

THRESHOLD = 20      # set to the threshold chosen from the RF sweep
GROUP_COL = "gnd"

# %%
df = pd.read_csv(PATH_DATA)
df = df[df["wiener_sachtext_formel_variants_a"].notna()]
df = df[df["word_count_sunset"] >= 500].copy()
df = compute_proxy_count(df)
df["canon_binary"] = (df["n_proxies"] >= THRESHOLD).astype(int)
authors = df.drop_duplicates(GROUP_COL)
print(f"{len(df)} texts | {len(authors)} authors")

SOURCES = {
    "University reading lists": [c for c in COUNT_PROXIES if c.endswith("_readinglist")],
    "Literary histories": REGISTRIES,
    "Reclam (current)": ["auth_reclam_current"],
    "Wikipedia": WIKI_BINARIES,
}

# %%
# per source type: number of items, share of authors/texts listed by >= 1 item
rows = []
for name, cols in SOURCES.items():
    hit_a = authors[cols].fillna(0).sum(axis=1) >= 1
    hit_t = df[cols].fillna(0).sum(axis=1) >= 1
    rows.append({"source": name, "items": len(cols),
                 "authors_pct": 100 * hit_a.mean(), "texts_pct": 100 * hit_t.mean()})
src = pd.DataFrame(rows)
print(src.round(1).to_string(index=False))

pos_t = 100 * df["canon_binary"].mean()
pos_a = authors["canon_binary"].sum()
print(f"\nthreshold {THRESHOLD}: {pos_t:.1f}% of texts canon, {pos_a} authors "
      f"({100 * pos_a / len(authors):.1f}%)")

# where do the canon authors come from? (reading lists are 40 of the 64 proxies)
canon = authors[authors["canon_binary"] == 1]
n_hist = canon[REGISTRIES].fillna(0).sum(axis=1)
n_lists = canon[SOURCES["University reading lists"]].fillna(0).sum(axis=1)
print(f"canon authors: {(n_hist >= 1).mean():.0%} in >= 1 literary history, "
      f"{(n_hist >= 3).mean():.0%} in >= 3; median {n_lists.median():.0f} lists / "
      f"{n_hist.median():.0f} histories")

# %%
# LaTeX
lines = [f"{r.source} & {r.items} & {r.authors_pct:.1f} & {r.texts_pct:.1f} \\\\"
         for r in src.itertuples()]
latex = (
    "\\begin{table}[htbp]\n\\centering \\small\n\\begin{tabular}{lrrr}\n\\toprule\n"
    "Source & Items & \\makecell[r]{Authors\\\\listed (\\%)} & \\makecell[r]{Texts\\\\listed (\\%)} \\\\\n"
    "\\midrule\n" + "\n".join(lines) + "\n\\midrule\n"
    f"\\textbf{{Canon}} ($\\geq${THRESHOLD} items) & {len(COUNT_PROXIES) + len(WIKI_BINARIES)} & "
    f"{100 * pos_a / len(authors):.1f} & {pos_t:.1f} \\\\\n"
    "\\bottomrule\n\\end{tabular}\n"
    f"\\caption{{Canon proxies and the resulting canon label (N = {len(df):,} texts, "
    f"{len(authors)} authors). Listed: share listed by at least one item of the source. "
    f"An author is canonical if at least {THRESHOLD} of the {len(COUNT_PROXIES) + len(WIKI_BINARIES)} "
    "items list them.}\n\\label{tab:canon_counts}\n\\end{table}"
)
print(latex)
PATH_OUT_TEX.write_text(latex)

# %%
# Per-text canon label for the GAMMs (R): computed per author on the RF sample above, then
# mapped by author to every text in the raw CSV (the R notebook filters slightly differently).
PATH_OUT_LABELS = Path("data") / "canon_labels.csv"
author_label = authors.set_index(GROUP_COL)[["n_proxies", "canon_binary"]]
raw = pd.read_csv(PATH_DATA)[["filename", GROUP_COL]]
labels = raw.join(author_label, on=GROUP_COL)[["filename", "n_proxies", "canon_binary"]]
labels.to_csv(PATH_OUT_LABELS, index=False)
print(f"wrote {PATH_OUT_LABELS}: {labels['canon_binary'].notna().sum()} of {len(labels)} texts labelled")

# %%
# Texts per decade, canon vs. non-canon (stacked), for the corpus section
FIGS_DIR = Path.cwd() / "figs"
FIGS_DIR.mkdir(exist_ok=True)
d = df.dropna(subset=["year_approx"]).copy()
d["decade"] = (d["year_approx"] // 10 * 10).astype(int)
counts = d.groupby(["decade", "canon_binary"]).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(counts.index, counts[0], width=8, color="#a6a6a6", label="NON-CANON")
ax.bar(counts.index, counts[1], width=8, bottom=counts[0], color="#e8a09a", label="CANON")
for dec, total in counts.sum(axis=1).items():
    ax.text(dec, total + 8, str(total), ha="center", va="bottom", fontsize=11)
ax.set_xlabel("Decade", fontsize=13)
ax.set_ylabel("Number of texts", fontsize=13)
ax.set_xticks(range(counts.index.min(), counts.index.max() + 1, 20))
ax.tick_params(labelsize=11)
ax.grid(axis="y", color="#e5e5e5")
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False, fontsize=12)
fig.tight_layout()
fig.savefig(FIGS_DIR / "texts_per_decade.png", dpi=300, facecolor="white")
fig.savefig(FIGS_DIR / "texts_per_decade.pdf", facecolor="white")
plt.show()
print(counts.assign(canon_share=lambda c: (c[1] / c.sum(axis=1)).round(2)).to_string())
