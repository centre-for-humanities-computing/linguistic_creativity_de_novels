# %% [markdown]
# # Random Forest: binary classification of canon status from textual features
# One combined target: an author is canon if at least N proxies (reading lists, literary
# histories, Reclam current, Wikipedia) list them. N is swept; CV is grouped by author (`gnd`).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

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
from combined_canons import COUNT_PROXIES, compute_proxy_count

# %%
# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
PATH_DATA = "data/sunset_metadata_1119.csv"
PATH_OUT_METRICS = "rf_metrics_sweep.csv"
PATH_OUT_IMPORTANCE = "rf_feature_importance_best.csv"
PATH_OUT_PLOT = "rf_threshold_sweep.png"
PATH_OUT_TEX = "rf_results_table.tex"

GROUP_COL = "gnd"            # author id -> no author in train and val of the same fold
MIN_WORDS = 500              # minimum text length (word_count_sunset)

TARGET = "canon_binary"      # 1 if the author is listed by >= threshold proxies
THRESHOLDS = range(1, 41)    # above ~40 too few positive authors are left for stable CV

# "Best" = highest mean CV value of this metric. F1/AP depend strongly on the positive rate
# (which changes with the threshold), ROC-AUC does not -> default is roc_auc_mean.
SELECTION_METRIC = "roc_auc_mean"

RANDOM_STATE = 421
N_SPLITS = 10
N_ESTIMATORS = 600
N_PERMUTATIONS = 100
COMPUTE_IMPORTANCE = True    # only used for the best threshold (slow)
RF_PARAMS = {"min_samples_leaf": 100}       # overrides the defaults in get_rf_classifier

CATEGORICAL_FEATURES = ["cefr"]

# Textual features
FEATURES = [
    "flesch_reading_ease", "wiener_sachtext_formel_variants_a",
    "wiener_sachtext_formel_variants_b", "wiener_sachtext_formel_variants_c",
    "zix_score", "MTLD", "CTTR", "text_length_log",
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
print(f"{len(COUNT_PROXIES) + 1} proxies counted (incl. Wikipedia); max per author {md['n_proxies'].max():.0f}")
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
def cross_validate_rf(X, y, groups, model, n_splits=N_SPLITS, n_permutations=N_PERMUTATIONS,
                      random_state=RANDOM_STATE, compute_importance=COMPUTE_IMPORTANCE):
    """Stratified, author-grouped CV. Returns per-fold metrics and per-fold permutation importance."""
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
        y_pred_tr = fold_model.predict(X_tr)
        y_prob = fold_model.predict_proba(X_va)[:, 1]
        y_prob_tr = fold_model.predict_proba(X_tr)[:, 1]

        # ROC-AUC / AP are only defined if both classes occur in the validation fold
        has_both = y_va.nunique() == 2
        val_auc = roc_auc_score(y_va, y_prob) if has_both else np.nan
        val_ap = average_precision_score(y_va, y_prob) if has_both else np.nan
        train_auc = roc_auc_score(y_tr, y_prob_tr)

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
            "balanced_accuracy_train": balanced_accuracy_score(y_tr, y_pred_tr),
        })

        if compute_importance:
            perm = permutation_importance(
                fold_model, X_va, y_va,
                scoring="roc_auc",
                n_repeats=n_permutations,
                random_state=random_state,
                n_jobs=-1,
            )
            for feat, m, s in zip(X.columns, perm.importances_mean, perm.importances_std):
                importance_results.append(
                    {"fold": fold, "feature": feat, "importance": m, "importance_std": s}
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
        importance_df.groupby("feature")
        .agg(
            importance_mean=("importance", "mean"),
            importance_std=("importance", "std"),
            importance_min=("importance", "min"),
            importance_max=("importance", "max"),
        )
        .sort_values("importance_mean", ascending=False)
    )
    summary["rank"] = np.arange(1, len(summary) + 1)
    return summary


# %% [markdown]
# ## 5. Run all targets

# %%
def classify_binary(data, targets, features=FEATURES, rf_params=None,
                    n_estimators=N_ESTIMATORS, n_splits=N_SPLITS,
                    n_permutations=N_PERMUTATIONS, random_state=RANDOM_STATE,
                    compute_importance=COMPUTE_IMPORTANCE):
    """CV Random Forest for every target. Returns (metrics_df, importance_df)."""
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
        fold_results, importance_results = cross_validate_rf(
            X, y, groups=data[GROUP_COL], model=model,
            n_splits=n_splits, n_permutations=n_permutations,
            random_state=random_state, compute_importance=compute_importance,
        )

        row = {
            "target": target,
            "positive_class_ratio": p,
            "f1_always_positive": f1_always_pos,
            "f1_random": f1_random,
            **summarize_folds(fold_results),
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


def run_threshold(threshold, compute_importance):
    d = with_target(md, threshold)
    m_df, fi_df = classify_binary(d, [TARGET], rf_params=RF_PARAMS,
                                  compute_importance=compute_importance)
    m_df["threshold"] = threshold
    m_df["n_pos_authors"] = d.loc[d[TARGET] == 1, GROUP_COL].nunique()
    if not fi_df.empty:
        fi_df["threshold"] = threshold
    return m_df, fi_df


# %% [markdown]
# ## 6. Sweep (no permutation importance -> fast)

# %%
sweep = pd.concat([run_threshold(n, compute_importance=False)[0] for n in THRESHOLDS],
                  ignore_index=True)
BEST = int(sweep.loc[sweep[SELECTION_METRIC].idxmax(), "threshold"])   # ties -> lowest
print(f"Best threshold by {SELECTION_METRIC}: {BEST}")

# %% [markdown]
# ## 7. Best threshold again, with permutation importance

# %%
best_metrics, importance = run_threshold(BEST, compute_importance=COMPUTE_IMPORTANCE)
importance.head(20)

# %%
sweep["selected"] = sweep["threshold"] == BEST
front = ["threshold", "selected", "positive_class_ratio", "n_pos_authors"]
sweep = sweep[front + [c for c in sweep.columns if c not in front]]
sweep.to_csv(PATH_OUT_METRICS, index=False)
importance.to_csv(PATH_OUT_IMPORTANCE, index=False)
sweep[front + ["roc_auc_mean", "roc_auc_std", "avg_precision_mean", "f1_mean", "f1_random"]].round(3)

# %% [markdown]
# ## 8. Plot: ROC-AUC per threshold (top) and its change per +1 threshold (bottom)

# %%
t = sweep["threshold"]
auc, sd = sweep["roc_auc_mean"], sweep["roc_auc_std"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True,
                               gridspec_kw={"height_ratios": [2, 1]})
ax1.plot(t, auc, color="black", marker="o", ms=3, label="ROC-AUC (mean over folds)")
ax1.fill_between(t, auc - sd, auc + sd, color="black", alpha=0.15, label="± SD over folds")
ax1.axvline(BEST, color="red", ls="--", lw=1, label=f"best threshold ({BEST})")
ax1.set_ylabel("ROC-AUC")
ax1r = ax1.twinx()
ax1r.plot(t, sweep["positive_class_ratio"], color="grey", ls=":", label="positive share of texts")
ax1r.set_ylabel("positive share of texts", color="grey")
ax1r.set_ylim(0, 1)
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1r.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower right")

delta = auc.diff()
ax2.bar(t, delta, color=np.where(delta >= 0, "black", "lightgrey"))
ax2.axhline(0, color="black", lw=0.8)
ax2.set_ylabel(r"$\Delta$ ROC-AUC (+1)")
ax2.set_xlabel("threshold: minimum number of proxies listing the author")
fig.tight_layout()
fig.savefig(PATH_OUT_PLOT, dpi=300, facecolor="white")
plt.show()

# %% [markdown]
# ## 9. LaTeX table of the sweep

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
