# %% [markdown]
# # Random Forest: binary classification of canon status from textual features
# One combined target: an author is canon if at least N proxies (reading lists, literary
# histories, Reclam current, Wikipedia) list them. N is swept; CV is grouped by author (`gnd`).

# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from pathlib import Path

from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# canon proxies + target definitions live in combined_canons.py (same folder)
from combined_canons import COUNT_PROXIES, REGISTRIES, compute_proxy_count
from feature_labels import FAMILY_NAMES, LABELS

# %%
# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
PATH_DATA = "data/sunset_metadata_1119.csv"
CWD = Path.cwd()
OUTPUT_DIR = CWD / "output"
FIGS_DIR = CWD / "figs"
OUTPUT_DIR.mkdir(exist_ok=True)
FIGS_DIR.mkdir(exist_ok=True)
PATH_OUT_METRICS = OUTPUT_DIR / "rf_metrics_sweep.csv"
PATH_OUT_IMPORTANCE = OUTPUT_DIR / "rf_feature_importance_best.csv"
PATH_OUT_PLOT = FIGS_DIR / "rf_threshold_sweep.png"
PATH_OUT_TEX = OUTPUT_DIR / "rf_results_table.tex"

GROUP_COL = "gnd"            # author id -> no author in train and val of the same fold
MIN_WORDS = 500              # minimum text length (word_count_sunset)

TARGET = "canon_binary"      # 1 if the author is listed by >= threshold proxies
THRESHOLDS = range(1, 41)
# Skip thresholds with fewer positive AUTHORS than this (30 authors / 5 folds = ~6 per validation
# fold). 30 authors is reached at about 24 proxies, so the sweep stops there, not at 40.
MIN_POS_AUTHORS = 30

# "Best" = highest mean CV value of this metric. F1/AP depend strongly on the positive rate
# (which changes with the threshold), ROC-AUC does not -> default is roc_auc_mean.
SELECTION_METRIC = "roc_auc_mean"

RANDOM_STATE = 421
# Sweep: repeated 5-fold CV (5 different author shuffles), fewer trees -> stable and fast.
# 5 folds (not 10) so each validation fold holds more canon authors.
SWEEP_SPLITS = 5
SWEEP_REPEATS = 5
SWEEP_ESTIMATORS = 300
# Final model at the chosen threshold
N_SPLITS = 5          # 5 folds: ~7 canon authors per validation fold at n = 20
N_ESTIMATORS = 600
FINAL_REPEATS = 5     # repeated like the sweep -> 25 folds in total
N_PERMUTATIONS = 20   # shuffles per feature and fold (25 folds -> 500 per feature)
COMPUTE_IMPORTANCE = True    # only used for the best threshold (slow)
# Grouped permutation importance (final model): features correlated at |Spearman rho| >= GROUP_CORR
# are clustered and shuffled TOGETHER, so correlated features no longer split the credit.
GROUP_CORR = 0.7
N_GROUP_PERMUTATIONS = 20
PATH_OUT_GROUPS = OUTPUT_DIR / "feature_groups.csv"
PATH_OUT_GROUP_IMPORTANCE = OUTPUT_DIR / "rf_group_importance_best.csv"
RF_PARAMS = {"min_samples_leaf": 100}       # overrides the defaults in get_rf_classifier

CATEGORICAL_FEATURES = ["cefr"]

# Textual features
FEATURES = [
    "flesch_reading_ease", "wiener_sachtext_formel_variants_a",
    "wiener_sachtext_formel_variants_b", "wiener_sachtext_formel_variants_c",
    "zix_score", "MTLD", "CTTR",   # text length left out: not a stylistic feature
    "average_sentence_length", "average_word_length",
    "unigram_entropy_normalized", "bigram_entropy_normalized",
    "sentiment_avg", "sentiment_std", "start_avg", "end_avg",
    "end_mean_difference", "approximate_entropy",
    "active_passive_ratio", "nominal_style_ratio", "nominal_verb_ratio",
    "noun_ttr", "verb_ttr", "personal_pronoun_ratio", "function_word_ratio",
    "past_tense_ratio", "present_tense_ratio", "adjective_adverb_ratio",
    "dass_ratio", "avg_ndd", "std_ndd", "avg_mdd", "std_mdd", "cefr",
]

# %% [markdown]
# ## 1. Load data

# %%
df = pd.read_csv(PATH_DATA)
df = df[df["wiener_sachtext_formel_variants_a"].notna()]
df = df[df["word_count_sunset"] >= MIN_WORDS].copy()

md = df.copy()
md["text_length_log"] = np.log(md["text_length"])
md = compute_proxy_count(md)      # n_proxies (merges the 3 near-identical reading lists)

assert md[GROUP_COL].notna().all(), f"{GROUP_COL} contains NaN (needed for grouped CV)"
print(f"{len(md)} texts | {md[GROUP_COL].nunique()} authors")

# %% [markdown]
# ## 2. Positive rate per threshold

# %%
print(f"{len(COUNT_PROXIES) + 2} proxies counted (incl. 2 Wikipedia); max per author {md['n_proxies'].max():.0f}")
print({n: round((md["n_proxies"] >= n).mean(), 3) for n in THRESHOLDS})

# %% [markdown]
# ## 3. Model

# %%
def build_preprocessor(X, categorical_features=CATEGORICAL_FEATURES):
    """Median imputation for numeric features, most-frequent imputation + one-hot for
    categorical ones. No scaling (not needed for tree models)."""
    cat_cols = [c for c in categorical_features if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]

    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        cat = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat, cat_cols))
    return ColumnTransformer(transformers)


def build_rf_model(X, n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, **rf_params):
    params = dict(
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )
    params.update(rf_params)   # overrides the defaults
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, **params)
    return Pipeline([("preprocessor", build_preprocessor(X)), ("classifier", rf)])


# %% [markdown]
# ## 4. Grouped cross-validation

# %%
def feature_groups(X, cut=GROUP_CORR):
    """Cluster numeric features by |Spearman rho| (average linkage); categorical ones stay alone.
    Each group is named after its most central member (+ number of other members)."""
    num = [c for c in X.columns if c not in CATEGORICAL_FEATURES]
    rho = X[num].corr(method="spearman").abs().fillna(0)
    dist = 1 - rho.values.copy()
    np.fill_diagonal(dist, 0)
    labels = fcluster(linkage(squareform(dist, checks=False), "average"), t=1 - cut, criterion="distance")
    groups = {}
    for lab in sorted(set(labels)):
        cols = [c for c, l in zip(num, labels) if l == lab]
        centre = rho.loc[cols, cols].mean().idxmax()
        name = centre if len(cols) == 1 else f"{centre} (+{len(cols) - 1})"
        groups[name] = cols
    for c in X.columns:
        if c in CATEGORICAL_FEATURES:
            groups[c] = [c]
    return groups


def grouped_permutation_importance(model, X_va, y_va, groups, n_repeats, seed):
    """Drop in ROC-AUC when all columns of a group are shuffled together (same row order,
    so the correlation inside the group is kept)."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y_va, model.predict_proba(X_va)[:, 1])
    out = {}
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X_va.copy()
            Xp[cols] = Xp[cols].to_numpy()[rng.permutation(len(Xp))]
            drops.append(base - roc_auc_score(y_va, model.predict_proba(Xp)[:, 1]))
        out[name] = (np.mean(drops), np.std(drops))
    return out


def cross_validate_rf(X, y, groups, model, n_splits=N_SPLITS, n_permutations=N_PERMUTATIONS,
                      random_state=RANDOM_STATE, compute_importance=COMPUTE_IMPORTANCE,
                      train_scores=True, groups_to_permute=None):
    """Stratified, author-grouped CV. Returns per-fold metrics and per-fold permutation importance.
    train_scores=False skips the (slow) predictions on the training data."""
    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    groups = pd.Series(groups).reset_index(drop=True)
    assert len(X) == len(y) == len(groups)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_results, importance_results = [], []
    for fold, (tr, va) in enumerate(
        tqdm(cv.split(X, y, groups=groups), total=n_splits, desc="CV folds"), start=1
    ):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]
        assert set(groups.iloc[tr]).isdisjoint(groups.iloc[va])   # no author in both

        fold_model = clone(model).fit(X_tr, y_tr)
        y_pred = fold_model.predict(X_va)
        y_prob = fold_model.predict_proba(X_va)[:, 1]
        if train_scores:
            y_pred_tr = fold_model.predict(X_tr)
            y_prob_tr = fold_model.predict_proba(X_tr)[:, 1]

        # ROC-AUC / AP are only defined if both classes occur in the validation fold
        has_both = y_va.nunique() == 2
        val_auc = roc_auc_score(y_va, y_prob) if has_both else np.nan
        val_ap = average_precision_score(y_va, y_prob) if has_both else np.nan
        train_auc = roc_auc_score(y_tr, y_prob_tr) if train_scores else np.nan

        fold_results.append({
            "fold": fold,
            "n_train": len(tr),
            "n_val": len(va),
            "n_groups_val": groups.iloc[va].nunique(),
            "pos_rate_val": y_va.mean(),
            "roc_auc": val_auc,
            "avg_precision": val_ap,
            "accuracy": accuracy_score(y_va, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_va, y_pred),
            "f1": f1_score(y_va, y_pred, zero_division=0),
            "precision": precision_score(y_va, y_pred, zero_division=0),
            "recall": recall_score(y_va, y_pred, zero_division=0),
            # overfitting diagnostics
            "roc_auc_train": train_auc,
            "auc_gap": train_auc - val_auc,
            "balanced_accuracy_train": (balanced_accuracy_score(y_tr, y_pred_tr)
                                        if train_scores else np.nan),
        })

        # importance needs ROC-AUC, which is undefined if the fold has no canon author
        if compute_importance and has_both:
            perm = permutation_importance(
                fold_model, X_va, y_va,
                scoring="roc_auc",
                n_repeats=n_permutations,
                random_state=random_state,
                n_jobs=-1,
            )
            for feat, m, s in zip(X.columns, perm.importances_mean, perm.importances_std):
                importance_results.append(
                    {"level": "feature", "fold": fold, "feature": feat, "importance": m, "importance_std": s}
                )
            if groups_to_permute and has_both:
                gi = grouped_permutation_importance(fold_model, X_va, y_va, groups_to_permute,
                                                    N_GROUP_PERMUTATIONS, random_state + fold)
                for name, (m, s) in gi.items():
                    importance_results.append(
                        {"level": "group", "fold": fold, "feature": name, "importance": m, "importance_std": s}
                    )

    return pd.DataFrame(fold_results), pd.DataFrame(importance_results)


METRICS = ["accuracy", "balanced_accuracy", "roc_auc", "avg_precision", "f1", "precision", "recall"]


def summarize_folds(fold_results):
    """Mean and std over folds -> flat dict {metric_mean, metric_std}."""
    out = {}
    for m in METRICS:
        out[f"{m}_mean"] = fold_results[m].mean()
        out[f"{m}_std"] = fold_results[m].std()
    return out


def summarize_importance(importance_df):
    """Permutation importance aggregated over folds, sorted descending."""
    if importance_df.empty:
        return pd.DataFrame()
    summary = (
        importance_df.groupby(["level", "feature"])
        .agg(
            importance_mean=("importance", "mean"),
            importance_std=("importance", "std"),
            importance_min=("importance", "min"),
            importance_max=("importance", "max"),
        )
        .sort_values("importance_mean", ascending=False)
    )
    summary["rank"] = summary.groupby(level="level").cumcount() + 1
    return summary


# %% [markdown]
# ## 5. Run all targets

# %%
def classify_binary(data, targets, features=FEATURES, rf_params=None,
                    n_estimators=N_ESTIMATORS, n_splits=N_SPLITS,
                    n_permutations=N_PERMUTATIONS, random_state=RANDOM_STATE,
                    compute_importance=COMPUTE_IMPORTANCE, n_repeats=1, train_scores=True,
                    groups_to_permute=None):
    """CV Random Forest for every target, repeated n_repeats times with different author shuffles.
    Returns (metrics_df, importance_df)."""
    rf_params = rf_params or {}
    metric_rows, importance_dfs = [], []

    for target in targets:
        print(f"Predicting target: {target}")
        X = data[features]
        y = data[target].astype(int)
        assert y.nunique() == 2, f"{target}: only one class present (threshold too high/low?)"

        # Trivial reference classifiers (expected F1 of the positive class)
        p = y.mean()
        f1_always_pos = 2 * p / (1 + p)
        f1_random = 2 * (p * 0.5) / (p + 0.5)    # coin flip
        print(f"  positive rate {p:.4f} | F1 always-positive {f1_always_pos:.4f} | "
              f"F1 coin-flip {f1_random:.4f}")

        model = build_rf_model(X, n_estimators=n_estimators, random_state=random_state, **rf_params)
        folds, imps = [], []
        for rep in range(n_repeats):
            f, i = cross_validate_rf(
                X, y, groups=data[GROUP_COL], model=model,
                n_splits=n_splits, n_permutations=n_permutations,
                random_state=random_state + rep, compute_importance=compute_importance,
                train_scores=train_scores, groups_to_permute=groups_to_permute,
            )
            folds.append(f.assign(repeat=rep))
            imps.append(i)
        fold_results = pd.concat(folds, ignore_index=True)
        importance_results = pd.concat(imps, ignore_index=True)

        row = {
            "target": target,
            "positive_class_ratio": p,
            "f1_always_positive": f1_always_pos,
            "f1_random": f1_random,
            **summarize_folds(fold_results),
            # how much the mean AUC moves between author shuffles (split-to-split noise)
            "roc_auc_repeat_sd": fold_results.groupby("repeat")["roc_auc"].mean().std(),
        }
        metric_rows.append(row)
        print(f"  ROC-AUC {row['roc_auc_mean']:.3f} | F1 {row['f1_mean']:.3f} "
              f"| AP {row['avg_precision_mean']:.3f}\n")

        fi = summarize_importance(importance_results)
        if not fi.empty:
            fi = fi.reset_index()
            fi["target"] = target
            importance_dfs.append(fi)

    importance_df = pd.concat(importance_dfs, ignore_index=True) if importance_dfs else pd.DataFrame()
    return pd.DataFrame(metric_rows), importance_df


# %%
def with_target(data, threshold):
    d = data.copy()
    d[TARGET] = (d["n_proxies"] >= threshold).astype(int)
    return d


def run_threshold(threshold, final=False):
    """final=False: sweep settings (repeated 5-fold, 300 trees, no importance, no train scores).
    final=True: 10-fold, 600 trees, permutation importance."""
    d = with_target(md, threshold)
    if final:
        m_df, fi_df = classify_binary(d, [TARGET], rf_params=RF_PARAMS,
                                      compute_importance=COMPUTE_IMPORTANCE,
                                      groups_to_permute=GROUPS, n_repeats=FINAL_REPEATS)
    else:
        m_df, fi_df = classify_binary(d, [TARGET], rf_params=RF_PARAMS, compute_importance=False,
                                      n_splits=SWEEP_SPLITS, n_estimators=SWEEP_ESTIMATORS,
                                      n_repeats=SWEEP_REPEATS, train_scores=False)
    m_df["threshold"] = threshold
    m_df["n_pos_authors"] = d.loc[d[TARGET] == 1, GROUP_COL].nunique()
    if not fi_df.empty:
        fi_df["threshold"] = threshold
    return m_df, fi_df


# %%
GROUPS = feature_groups(md[FEATURES])
pd.DataFrame([(g, c) for g, cols in GROUPS.items() for c in cols],
             columns=["group", "feature"]).to_csv(PATH_OUT_GROUPS, index=False)
print(f"{len(GROUPS)} feature groups (|rho| >= {GROUP_CORR}):")
for g, cols in GROUPS.items():
    if len(cols) > 1:
        print(f"  {g}: {cols}")

# %% [markdown]
# ## 6. Sweep (no permutation importance -> fast)

# %%
pos_authors = {n: md.loc[md["n_proxies"] >= n, GROUP_COL].nunique() for n in THRESHOLDS}
used = [n for n in THRESHOLDS if pos_authors[n] >= MIN_POS_AUTHORS]
print(f"sweeping thresholds {used[0]}-{used[-1]} (>= {MIN_POS_AUTHORS} positive authors)")
sweep = pd.concat([run_threshold(n)[0] for n in used],
                  ignore_index=True)
BEST = int(sweep.loc[sweep[SELECTION_METRIC].idxmax(), "threshold"])   # ties -> lowest
print(f"Best threshold by {SELECTION_METRIC}: {BEST}")

# %%
sweep["selected"] = sweep["threshold"] == BEST
front = ["threshold", "selected", "positive_class_ratio", "n_pos_authors"]
sweep = sweep[front + [c for c in sweep.columns if c not in front]]
sweep.to_csv(PATH_OUT_METRICS, index=False)
sweep[front + ["roc_auc_mean", "roc_auc_repeat_sd", "avg_precision_mean", "f1_mean", "f1_random"]].round(3)

# %% [markdown]
# ## 7. Plot: ROC-AUC per threshold

# %%
t = sweep["threshold"]
auc, sd = sweep["roc_auc_mean"], sweep["roc_auc_repeat_sd"]

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(t, auc, color="black", marker="o", ms=3, label=f"ROC-AUC (mean, {SWEEP_REPEATS}x{SWEEP_SPLITS}-fold CV)")
ax1.fill_between(t, auc - sd, auc + sd, color="black", alpha=0.15, label="± SD across repeats")
ax1.axvline(BEST, color="red", ls="--", lw=1, label=f"best threshold ({BEST})")
ax1.set_ylabel("ROC-AUC")
ax1r = ax1.twinx()
ax1r.plot(t, sweep["positive_class_ratio"], color="grey", ls=":", label="positive share of texts")
ax1r.set_ylabel("positive share of texts", color="grey")
ax1r.set_ylim(0, 1)
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1r.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")

ax1.set_xlabel("$n$ proxies")
fig.tight_layout()
fig.savefig(PATH_OUT_PLOT, dpi=300, facecolor="white")
plt.show()

# %% [markdown]
# ## 8. LaTeX table of the sweep

# %%
d = sweep.sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
d["rank"] = d["roc_auc_mean"].rank(method="min", ascending=False).astype(int)
rows = [
    f"{r['rank']} & {int(r['threshold'])} & {r['positive_class_ratio']:.3f} & {int(r['n_pos_authors'])} & "
    f"{r['roc_auc_mean']:.3f} & {r['avg_precision_mean']:.3f} & {r['f1_mean']:.3f} \\\\"
    for _, r in d.iterrows()
]
latex = (
    "\\begin{table}[htbp]\n\\centering \\small\n\\begin{tabular}{rrrrrrr}\n\\toprule\n"
    "Rank & Threshold & \\makecell[r]{Positive\\\\Class Ratio} & \\makecell[r]{Positive\\\\Authors} & "
    "ROC-AUC & \\makecell[r]{Average\\\\Precision} & F1 \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}\n"
    "\\caption{Classification results for all thresholds (minimum number of proxies listing the author), "
    "ranked by ROC-AUC.}\n\\label{tab:rf-thresholds}\n\\end{table}"
)
print(latex)
with open(PATH_OUT_TEX, "w") as f:
    f.write(latex)

# %% [markdown]
# ## 9. Final model: best threshold again, with permutation importance

# %%
best_metrics, importance = run_threshold(BEST, final=True)

# Reading lists are 40 of the 64 counted proxies -> check where the positive authors come from
pos = md[md["n_proxies"] >= BEST].drop_duplicates(GROUP_COL)
n_hist = pos[REGISTRIES].fillna(0).sum(axis=1)
n_lists = pos[[c for c in COUNT_PROXIES if c.endswith("_readinglist")]].fillna(0).sum(axis=1)
print(f"{len(pos)} positive authors at threshold {BEST}: "
      f"{(n_hist >= 1).mean():.0%} in >= 1 literary history, {(n_hist >= 3).mean():.0%} in >= 3; "
      f"{(n_lists >= 1).mean():.0%} on >= 1 reading list; "
      f"median {n_lists.median():.0f} lists / {n_hist.median():.0f} histories")
importance.head(20)

# %%
importance[importance["level"] == "feature"].to_csv(PATH_OUT_IMPORTANCE, index=False)
group_imp = importance[importance["level"] == "group"].copy()
group_imp["members"] = group_imp["feature"].map(lambda g: ", ".join(GROUPS[g]))
group_imp.to_csv(PATH_OUT_GROUP_IMPORTANCE, index=False)
group_imp[["feature", "importance_mean", "importance_std", "importance_min", "importance_max"]].round(4)

# %% [markdown]
# ## 10. LaTeX tables of the final model

# %%
PATH_OUT_FINAL_TEX = OUTPUT_DIR / "rf_final_tables.tex"
best_metrics["n_pos_authors"] = pos.shape[0]
best_metrics.to_csv(OUTPUT_DIR / "rf_final_metrics.csv", index=False)
m = best_metrics.iloc[0]

lab = lambda f: LABELS.get(f, f.replace("_", "\\_"))

def family_name(cols):
    if len(cols) == 1:
        return lab(cols[0])
    hits = [FAMILY_NAMES[c] for c in cols if c in FAMILY_NAMES]
    return hits[0] if hits else lab(cols[0]) + " family"

# Table 1: performance at the selected threshold
perf = (
    "\\begin{table}[htbp]\n\\centering \\small\n\\begin{tabular}{rrrrrr}\n\\toprule\n"
    "\\makecell[r]{Threshold\\\\$n$} & \\makecell[r]{Canon\\\\authors} & \\makecell[r]{Positive\\\\class ratio} & "
    "ROC-AUC & \\makecell[r]{Average\\\\precision} & F1 \\\\\n\\midrule\n"
    f"{BEST} & {int(m['n_pos_authors'])} & {m['positive_class_ratio']:.3f} & "
    f"{m['roc_auc_mean']:.3f} $\\pm$ {m['roc_auc_std']:.3f} & "
    f"{m['avg_precision_mean']:.3f} $\\pm$ {m['avg_precision_std']:.3f} & "
    f"{m['f1_mean']:.3f} $\\pm$ {m['f1_std']:.3f} \\\\\n"
    f"\\textit{{baseline}} & & & 0.500 & {m['positive_class_ratio']:.3f} & {m['f1_random']:.3f} \\\\\n"
    "\\bottomrule\n\\end{tabular}\n"
    f"\\caption{{Classification of canon status at the selected threshold (author mentioned by at least {BEST} "
    f"proxies). Mean $\\pm$ SD over {FINAL_REPEATS * N_SPLITS} folds ({FINAL_REPEATS} repetitions of {N_SPLITS}-fold author-grouped cross-validation). Baselines: chance "
    "(ROC-AUC), share of canonical texts (average precision), coin-flip classifier (F1).}\n"
    "\\label{tab:rf-final}\n\\end{table}"
)

# Table 2: grouped permutation importance (families of correlated features)
gi = group_imp.sort_values("importance_mean", ascending=False)
rows = []
for _, r in gi.iterrows():
    members = GROUPS[r["feature"]]
    name = (family_name(members) if len(members) == 1
            else f"\\textbf{{{family_name(members)}}} ({', '.join(lab(f) for f in members)})")
    rows.append(f"{name} & {r['importance_mean']:.3f} & {r['importance_std']:.3f} & "
                f"{r['importance_min']:.3f} & {r['importance_max']:.3f} \\\\")
imp = (
    "\\begin{table}[htbp]\n\\centering \\small\n"
    "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{6.5cm}rrrr}\n\\toprule\n"
    "Feature (group) & Mean & SD & Min & Max \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}\n"
    "\\caption{Permutation importance at the selected threshold: drop in ROC-AUC when a feature, or a group of "
    f"correlated features ($|\\rho| \\geq {GROUP_CORR}$), is shuffled; mean, SD, minimum and maximum over "
    f"{FINAL_REPEATS * N_SPLITS} cross-validation folds ({FINAL_REPEATS}$\\times${N_SPLITS}).}}\n\\label{{tab:rf-importance}}\n\\end{{table}}"
)
# Table 3: single-feature permutation importance (each feature shuffled alone), with its family
group_of = {f: g for g, cols in GROUPS.items() for f in cols}
fi = importance[importance["level"] == "feature"].sort_values("importance_mean", ascending=False)
rows = []
for _, r in fi.iterrows():
    fam = GROUPS[group_of[r["feature"]]]
    fam_txt = "" if len(fam) == 1 else family_name(fam)
    rows.append(f"{lab(r['feature'])} & {fam_txt} & {r['importance_mean']:.3f} & {r['importance_std']:.3f} & "
                f"{r['importance_min']:.3f} & {r['importance_max']:.3f} \\\\")
single = (
    "\\begin{table}[htbp]\n\\centering \\small\n\\begin{tabular}{llrrrr}\n\\toprule\n"
    "Feature & Family & Mean & SD & Min & Max \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}\n"
    "\\caption{Permutation importance of single features at the selected threshold: drop in ROC-AUC when the "
    f"feature alone is shuffled; mean, SD, minimum and maximum over {FINAL_REPEATS * N_SPLITS} cross-validation folds ({FINAL_REPEATS}$\\times${N_SPLITS}). "
    "Family: group of correlated features it belongs to (Table~\\ref{tab:rf-importance}); features in a family "
    "can substitute for each other, so their single values are low.}\n"
    "\\label{tab:rf-importance-single}\n\\end{table}"
)
print(perf + "\n\n" + imp + "\n\n" + single)
PATH_OUT_FINAL_TEX.write_text(perf + "\n\n" + imp + "\n\n" + single)
