# %% [markdown]
# # GAMM tables for the paper
# Combines the GAMM results (gamm_analyses.ipynb), the first-mover lags (lag_analysis.R) and the
# random-forest family importance (rf_classifier.py) into
#   1. a compact GAMM summary table (all features, grouped by feature family)
#   2. the pattern matrix: distinctive vs. not (RF) x diachronic pattern (GAMM + lag test)

# %%
import numpy as np
import pandas as pd
from pathlib import Path

from feature_labels import FAMILY_NAMES, LABELS

OUTPUT_DIR = Path.cwd() / "output"
PATH_OUT_TEX = OUTPUT_DIR / "gamm_tables.tex"
ALPHA = 0.05

gamm = pd.read_csv(OUTPUT_DIR / "gamm_results_all.csv")
lags = pd.read_csv(OUTPUT_DIR / "gamm_lags.csv")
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
d = d.merge(lags[["variable", "lag", "lag_lo", "lag_hi", "screened"]], on="variable", how="left")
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




def pattern(r):
    """Diachronic pattern from the GAMM tests and the lag test."""
    group_sig = r["p_group_adj"] < ALPHA
    diff_sig = r["p_diff_adj"] < ALPHA
    year_sig = r["p_year_adj"] < ALPHA
    if diff_sig and year_sig:
        if r["lag_lo"] > 0:
            return "canon leads"
        if r["lag_hi"] < 0:
            return "canon follows"
        return "trajectories differ, no lead"
    if diff_sig:
        return "canon deviates, non-canon flat"
    if group_sig:
        return "stable gap (parallel)"
    return "no difference"


d["pattern"] = d.apply(pattern, axis=1)
d = d.sort_values(["fam_importance", "fam_plain", "variable"], ascending=[False, True, True])
d.to_csv(OUTPUT_DIR / "gamm_patterns.csv", index=False)
print(d[["variable", "fam_plain", "distinctive", "p_group_adj", "p_diff_adj", "lag", "pattern"]]
      .to_string(index=False))

# %%
# Table 1: compact GAMM summary, grouped by family
rows, last_fam = [], None
for _, r in d.iterrows():
    if r["fam_plain"] != last_fam and len(members[r["group_key"]]) > 1:
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{r['fam_plain']}}}}} \\\\")
    last_fam = r["fam_plain"]
    indent = "\\quad " if len(members[r["group_key"]]) > 1 else ""
    lag = (f"{int(r['lag']):+d} [{int(r['lag_lo'])}, {int(r['lag_hi'])}]"
           if r["p_diff_adj"] < ALPHA and r["p_year_adj"] < ALPHA else "")
    rows.append(
        f"{indent}{lab(r['variable'])} & {diff_text(r)}{stars(r['p_group_adj'])} & "
        f"{r['edf_year']:.1f}{stars(r['p_year_adj'])} & {r['edf_diff']:.1f}{stars(r['p_diff_adj'])} & {lag} \\\\"
    )
summary = (
    "\\begin{table}[htbp]\n\\centering \\small\n\\begin{tabular}{lrrrl}\n\\toprule\n"
    "Feature & \\makecell[r]{Canon vs.\\\\non-canon} & \\makecell[r]{Year smooth\\\\(edf)} & "
    "\\makecell[r]{Difference\\\\smooth (edf)} & \\makecell[l]{Lag [95\\% CI]\\\\(years)} \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}\n"
    "\\caption{GAMM results per feature, grouped by feature family (ordered by family importance in the "
    "classifier). \\textbf{Canon vs.\\ non-canon}: average difference of canonical texts; \\% for log-link "
    "models, $^{o}$change in odds for Beta (logit) models, $^{a}$absolute difference for Gaussian models. "
    "\\textbf{Year smooth}: trajectory of non-canonical texts. \\textbf{Difference smooth}: deviation of the "
    "canonical trajectory. \\textbf{Lag}: years by which non-canonical texts follow canonical ones "
    "(positive = canon leads), estimated where both smooths are significant. Holm-adjusted: * $p<.05$, "
    "** $p<.01$, *** $p<.001$.}\n\\label{tab:gamm_summary}\n\\end{table}"
)

# %%
# Table 2: pattern matrix (rows: distinctive in the classifier or not; columns: diachronic pattern)
COLS = ["canon leads", "canon follows", "trajectories differ, no lead", "stable gap (parallel)",
        "no difference"]
HEAD = ["\\makecell[l]{Canon\\\\leads}", "\\makecell[l]{Canon\\\\follows}",
        "\\makecell[l]{Trajectories\\\\differ, no lead}", "\\makecell[l]{Stable gap\\\\(parallel)}",
        "\\makecell[l]{No canon\\\\difference}"]
other = d[~d["pattern"].isin(COLS)]
if len(other):
    print("not in matrix:", other[["variable", "pattern"]].to_dict("records"))


def cell(sub):
    return ", ".join(lab(v) for v in sub["variable"]) if len(sub) else "--"


lines = []
for flag, name in [(True, "Distinctive"), (False, "Not distinctive")]:
    sub = d[d["distinctive"] == flag]
    lines.append(f"{name} & " + " & ".join(cell(sub[sub["pattern"] == c]) for c in COLS) + " \\\\")
matrix = (
    "\\begin{table}[htbp]\n\\centering \\small\n"
    "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{1.8cm}"
    + ">{\\raggedright\\arraybackslash}p{2.2cm}" * len(COLS) + "}\n\\toprule\n"
    " & " + " & ".join(HEAD) + " \\\\\n\\midrule\n"
    + "\n\\addlinespace\n".join(lines)
    + "\n\\bottomrule\n\\end{tabular}\n"
    "\\caption{Features by distinctiveness and diachronic pattern. \\textbf{Distinctive}: the feature's family "
    "has a permutation importance clearly above zero in the classifier (mean $-$ 1 SD $>$ 0). "
    "\\textbf{Canon leads/follows}: canonical and non-canonical trajectories differ and the lag test locates "
    "the canon before/after non-canonical texts (95\\% CI excluding 0). \\textbf{Trajectories differ, no "
    "lead}: different trajectories, but no consistent lag. \\textbf{Stable gap}: level difference with "
    "parallel trajectories. H2 (canon as trendsetter) predicts the first column.}\n"
    "\\label{tab:feature_types}\n\\end{table}"
)
if len(other):
    matrix += "\n% not in matrix: " + "; ".join(f"{r.variable} ({r.pattern})" for r in other.itertuples())

print(summary + "\n\n" + matrix)
PATH_OUT_TEX.write_text(summary + "\n\n" + matrix)
