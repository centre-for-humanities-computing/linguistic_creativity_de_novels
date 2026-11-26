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

# %% [markdown]
# ## Direction matrix (who moves toward whom), per period
# gap_analysis.R gives both curves and the canon - non-canon gap at fixed years, and each curve's
# change between consecutive years (95% intervals). Per period and group:
#   moves  = its change interval excludes 0
#   toward = it moves in the direction of the other group's level (sign of the gap at the start)
# Only for features whose trajectories differ (difference smooth significant): only there does
# the gap change over time. Level difference only -> "stable gap"; neither -> "no difference".
# Period labels:
#   N->C   non-canon moves toward canon (canon does not move away)
#   C->N   canon moves toward non-canon (non-canon does not move away)
#   both   both move toward each other
#   shared one moves toward, the other away: a shared trend, the gap barely changes
#   apart  a group moves away (gap opens), nobody moves toward
#   -      no clear movement, or no gap to close (gap interval includes 0 at the start)

# %%
gaps = pd.read_csv(OUTPUT_DIR / "gamm_gaps.csv").sort_values(["variable", "year"])
gaps["sig"] = (gaps["gap_lo"] > 0) | (gaps["gap_hi"] < 0)
res = gamm.set_index("variable")


def moves(d, lo, hi, toward_sign):
    if lo <= 0 <= hi:
        return "still"
    return "toward" if d * toward_sign > 0 else "away"


def period_labels(v):
    g = gaps[gaps["variable"] == v].reset_index(drop=True)
    out = {}
    for i in range(1, len(g)):
        start, end = g.loc[i - 1], g.loc[i]
        key = f"{int(start['year'])}--{int(end['year'])}"
        gsign = 1 if start["gap"] > 0 else -1              # canon above (+) or below (-)
        n = moves(end["d_non"], end["d_non_lo"], end["d_non_hi"], gsign)      # toward canon
        c = moves(end["d_can"], end["d_can_lo"], end["d_can_hi"], -gsign)     # toward non-canon
        if not start["sig"]:                       # no gap to close
            out[key] = "apart" if end["sig"] else "--"
        elif (n, c) == ("toward", "toward"):
            out[key] = "both"
        elif "toward" in (n, c) and "away" in (n, c):
            out[key] = "shared"
        elif n == "toward":
            out[key] = "N$\\rightarrow$C"
        elif c == "toward":
            out[key] = "C$\\rightarrow$N"
        elif "away" in (n, c):
            out[key] = "apart"
        else:
            out[key] = "--"
    return out


def category(v):
    if res.loc[v, "p_diff_adj"] < ALPHA:
        return "trajectory"
    if res.loc[v, "p_group_adj"] < ALPHA:
        return "stable gap"
    return "no difference"


d["category"] = d["variable"].map(category)
grid = {v: period_labels(v) for v in d.loc[d["category"] == "trajectory", "variable"]}
PERIODS = list(next(iter(grid.values())).keys())


def cells(v):
    """3 matrix columns: N->C periods | C->N periods | no convergence (rest)."""
    cat = d.set_index("variable").loc[v, "category"]
    if cat == "stable gap":
        return "", "", "stable gap (parallel)"
    if cat == "no difference":
        return "", "", "no difference"
    lab_ = grid[v]
    nc = [p for p, l in lab_.items() if l in ("N$\\rightarrow$C", "both")]
    cn = [p for p, l in lab_.items() if l in ("C$\\rightarrow$N", "both")]
    apart = [p for p, l in lab_.items() if l == "apart"]
    shared = [p for p, l in lab_.items() if l == "shared"]
    rest = ([f"apart {', '.join(apart)}"] if apart else []) + ([f"shared trend {', '.join(shared)}"] if shared else [])
    if not (nc or cn or rest):
        rest = ["no clear movement"]
    return ", ".join(nc), ", ".join(cn), "; ".join(rest)


d[["toward_canon", "toward_non", "no_conv"]] = d["variable"].apply(lambda v: pd.Series(cells(v)))
print(d[["variable", "distinctive", "category", "toward_canon", "toward_non", "no_conv"]].to_string(index=False))
for v, l in grid.items():
    print(f"{v:28s}", "  ".join(f"{p}:{x}" for p, x in l.items()))

# %%
# Table: direction matrix, distinctive block above non-distinctive block
lines = []
for flag, name in [(True, "Distinctive"), (False, "Non-distinctive")]:
    sub = d[d["distinctive"] == flag]
    for i, (_, r) in enumerate(sub.iterrows()):
        label = f"\\multirow{{{len(sub)}}}{{*}}{{\\rotatebox{{90}}{{\\textbf{{{name}}}}}}}" if i == 0 else ""
        lines.append(f"{label} & {lab(r['variable'])} & {r['toward_canon']} & {r['toward_non']} & {r['no_conv']} \\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule"
matrix_all = (
    "% preamble: \\usepackage{multirow}\n"
    "\\begin{table}[htbp]\n\\centering\n\\small\n\\renewcommand{\\arraystretch}{1.15}\n"
    "\\begin{tabular}{c l p{2.4cm} p{2.4cm} p{3.6cm}}\n\\toprule\n"
    " & & \\textbf{Non-canon moves \\newline toward canon} & \\textbf{Canon moves \\newline toward non-canon} "
    "& \\textbf{No convergence} \\\\\n\\midrule\n"
    + "\n".join(lines)
    + "\n\\end{tabular}\n"
    "\\caption{Who moves toward whom, by period, for all features. \\textbf{Distinctive}: feature family with a "
    "permutation importance clearly above zero in the classifier. Direction is assessed only where the canonical "
    "trajectory differs from the non-canonical one (difference smooth significant); a group moves toward the other "
    "if its curve changes (95\\% interval excluding 0) in the direction of the other group's level, while the other "
    "does not move away. \\textbf{Shared trend}: one group moves toward, the other away, so the gap hardly changes. "
    "\\textbf{Apart}: the gap opens. \\textbf{Stable gap}: level difference with parallel trajectories. "
    "Period-by-period labels in Table~\\ref{tab:gamm_periods}.}\n\\label{tab:feature_types}\n\\end{table}"
)

# Table: period grid (appendix), trajectory features only
gl = [f"{lab(v)} & " + " & ".join(grid[v][p] for p in PERIODS) + " \\\\" for v in grid]
period_tab = (
    "\\begin{table}[htbp]\n\\centering\n\\small\n\\begin{tabular}{l" + "c" * len(PERIODS) + "}\n\\toprule\n"
    "Feature & " + " & ".join(PERIODS) + " \\\\\n\\midrule\n" + "\n".join(gl)
    + "\n\\bottomrule\n\\end{tabular}\n"
    "\\caption{Movement per period for features whose canonical trajectory differs from the non-canonical one. "
    "N$\\rightarrow$C: non-canon moves toward canon; C$\\rightarrow$N: canon moves toward non-canon; both: both "
    "move toward each other; shared: one moves toward, the other away (shared trend); apart: the gap opens; "
    "--: no clear movement or no gap.}\n\\label{tab:gamm_periods}\n\\end{table}"
)

# Table: the gaps themselves (appendix)
YRS = sorted(gaps["year"].unique())
gl = []
for _, r in d.iterrows():
    g = gaps[gaps["variable"] == r["variable"]].set_index("year")
    gl.append(f"{lab(r['variable'])} & " + " & ".join(
        (f"\\textbf{{{g.loc[y, 'gap']:.2g}}}" if g.loc[y, "sig"] else f"{g.loc[y, 'gap']:.2g}") for y in YRS) + " \\\\")
gap_tab = (
    "\\begin{table}[htbp]\n\\centering\n\\small\n\\begin{tabular}{l" + "r" * len(YRS) + "}\n\\toprule\n"
    "Feature & " + " & ".join(str(y) for y in YRS) + " \\\\\n\\midrule\n" + "\n".join(gl)
    + "\n\\bottomrule\n\\end{tabular}\n"
    "\\caption{Estimated gap between canonical and non-canonical texts (canon $-$ non-canon, in the feature's "
    "units) at selected years, from the GAMMs (random effects excluded). Bold: 95\\% interval excludes 0.}\n"
    "\\label{tab:gamm_gaps}\n\\end{table}"
)
(OUTPUT_DIR / "gamm_pattern_tables.tex").write_text(matrix_all + "\n\n" + period_tab + "\n\n" + gap_tab)
