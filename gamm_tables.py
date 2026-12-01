# %% [markdown]
# # GAMM tables for the paper
# Combines the GAMM results (gamm_analyses.ipynb) and the random-forest family importance
# (rf_classifier.py) into the GAMM summary table: does the canon differ in level and/or
# trajectory? All features, grouped into distinctive / non-distinctive and feature families.

# %%
import numpy as np
import pandas as pd
from pathlib import Path

from feature_labels import FAMILY_NAMES, LABELS

OUTPUT_DIR = Path.cwd() / "output"
PATH_OUT_TEX = OUTPUT_DIR / "gamm_tables.tex"
ALPHA = 0.05

gamm = pd.read_csv(OUTPUT_DIR / "gamm_results_all.csv")
groups = pd.read_csv(OUTPUT_DIR / "feature_groups.csv")
fam_imp = pd.read_csv(OUTPUT_DIR / "rf_group_importance_best.csv")

lab = lambda f: LABELS.get(f, f.replace("_", "\\_"))


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


# %%
# feature -> family (plain name) and family importance (RF, grouped permutation)
members = groups.groupby("group", sort=False)["feature"].apply(list).to_dict()


def family_name(cols):
    if len(cols) == 1:
        return lab(cols[0])
    return next((FAMILY_NAMES[c] for c in cols if c in FAMILY_NAMES), lab(cols[0]))


fam_of = {f: g for g, cols in members.items() for f in cols}
imp = fam_imp.set_index("feature")[["importance_mean", "importance_std"]]
# distinctive = family importance clearly above zero (mean - 1 SD > 0 over the 25 folds)
imp["distinctive"] = imp["importance_mean"] - imp["importance_std"] > 0

d = gamm.rename(columns={"family": "family_model"})        # model family, e.g. "Gamma (log)"
d["group_key"] = d["variable"].map(fam_of)
d["fam_plain"] = d["group_key"].map(lambda g: family_name(members[g]))   # feature family
d["fam_importance"] = d["group_key"].map(imp["importance_mean"])
d["distinctive"] = d["group_key"].map(imp["distinctive"])


def diff_text(r):
    """Group effect in interpretable units: % for log link, % odds for logit, raw for identity."""
    fam = r["family_model"]
    if "(log)" in fam:
        return f"{100 * (np.exp(r['b']) - 1):+.1f}\\%"
    if "(logit)" in fam:
        return f"{100 * (np.exp(r['b']) - 1):+.1f}\\%$^{{o}}$"
    return f"{r['b']:+.3f}$^{{a}}$"


d = d.sort_values(["fam_importance", "fam_plain", "variable"], ascending=[False, True, True])

# %%
# Table 1: GAMM summary -- does the canon differ in level and/or trajectory? All features,
# distinctive (classifier) block above the non-distinctive block, families as subheadings.
rows = []
for flag, name in [(True, "Distinctive"), (False, "Non-distinctive")]:
    sub = d[d["distinctive"] == flag]
    rows.append(f"\\multicolumn{{4}}{{l}}{{\\textbf{{{name}}}}} \\\\")
    last_fam = None
    for _, r in sub.iterrows():
        multi = len(members[r["group_key"]]) > 1
        if multi and r["fam_plain"] != last_fam:
            rows.append(f"\\multicolumn{{4}}{{l}}{{\\quad\\textit{{{r['fam_plain']}}}}} \\\\")
        last_fam = r["fam_plain"]
        indent = "\\qquad " if multi else "\\quad "
        rows.append(
            f"{indent}{lab(r['variable'])} & {diff_text(r)}{stars(r['p_group_adj'])} & "
            f"{r['edf_diff']:.1f}{stars(r['p_diff_adj'])} & {r['edf_year']:.1f}{stars(r['p_year_adj'])} \\\\"
        )
    rows.append("\\midrule")
rows[-1] = "\\bottomrule"
summary = (
    "\\begin{table}[htbp]\n\\centering \\small\n\\renewcommand{\\arraystretch}{1.1}\n"
    "\\begin{tabular}{lrrr}\n\\toprule\n"
    "Feature & \\makecell[r]{Level\\\\(canon vs.\\ non-canon)} & \\makecell[r]{Trajectory\\\\(difference smooth, edf)} & "
    "\\makecell[r]{Year smooth\\\\(non-canon, edf)} \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\end{tabular}\n"
    "\\caption{Does the canon differ from non-canonical texts? GAMM per feature (canon: author mentioned by at "
    "least 20 proxies). \\textbf{Level}: average difference of canonical texts; \\% for log-link models, "
    "$^{o}$change in odds for Beta (logit) models, $^{a}$absolute difference for Gaussian models. "
    "\\textbf{Trajectory}: deviation of the canonical from the non-canonical trajectory over time (edf: its "
    "complexity). \\textbf{Year smooth}: change of non-canonical texts over time. \\textbf{Distinctive}: feature "
    "family with a permutation importance clearly above zero in the classifier. Holm-adjusted: * $p<.05$, "
    "** $p<.01$, *** $p<.001$.}\n\\label{tab:gamm_summary}\n\\end{table}"
)
print(summary)
PATH_OUT_TEX.write_text(summary)
