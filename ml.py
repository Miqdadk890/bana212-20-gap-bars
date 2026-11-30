"""
ml.py — ML filter for the 20-gap-bar strategy

Idea: the model predicts p = P(trade is profitable) from features known at the
signal close. We only take trades the model likes, then compare against the
baseline of taking every signal.

Workflow (see notebooks 09 and 10):
  1. chronological split: train / validation / test (never shuffle)
  2. tune each model with time-series cross-validation INSIDE the training period
  3. pick the best model and the decision threshold on the VALIDATION period
  4. run the TEST period once and compare with the baseline
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
# Note: HistGradientBoostingClassifier is not used because its compiled file is
# blocked by Windows Application Control on our machine.
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from assemble import baseline_metrics
from features import CATEGORICAL_COLS, FEATURE_COLS


# =====================================================================
# 1. Chronological split
# =====================================================================

def time_split(dataset: pd.DataFrame, val_start: str = "2024-07-01",
               test_start: str = "2025-07-01"):
    """
    Split filled trades by signal date into train / validation / test.

    Trades that START in one period but EXIT in the next are dropped
    (an "embargo"): their outcome was not yet known at the cut-off, so keeping
    them would leak future information into the earlier period.
    """
    df = dataset[dataset["status"] == "filled"].copy()
    df = df.sort_values("signal_date").reset_index(drop=True)
    vs, ts = pd.Timestamp(val_start), pd.Timestamp(test_start)

    train = df[(df["signal_date"] < vs) & (df["exit_date"] < vs)]
    val = df[(df["signal_date"] >= vs) & (df["signal_date"] < ts) & (df["exit_date"] < ts)]
    test = df[df["signal_date"] >= ts]

    n_dropped = len(df) - len(train) - len(val) - len(test)
    print(f"train {len(train)} | validation {len(val)} | test {len(test)} "
          f"| dropped at boundaries {n_dropped}")
    return train, val, test


# =====================================================================
# 2. Models
# =====================================================================

def _preprocessor(scale: bool) -> ColumnTransformer:
    """
    Numeric features: fill missing values with the median (learned on training
    data only), optionally standardise. Categorical features: one-hot encode.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), FEATURE_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])


def model_candidates() -> dict:
    """Three models, each with a small hyperparameter grid."""
    return {
        "logistic": (
            Pipeline([("prep", _preprocessor(scale=True)),
                      ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
            {"model__C": [0.001, 0.01, 0.1, 1.0]},
        ),
        "random_forest": (
            Pipeline([("prep", _preprocessor(scale=False)),
                      ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                       random_state=42, n_jobs=-1))]),
            {"model__max_depth": [2, 3, 5, 8], "model__min_samples_leaf": [10, 20, 50]},
        ),
        "gradient_boosting": (
            Pipeline([("prep", _preprocessor(scale=False)),
                      ("model", GradientBoostingClassifier(subsample=0.8, random_state=42))]),
            {"model__learning_rate": [0.01, 0.03, 0.1], "model__max_depth": [1, 2, 3],
             "model__n_estimators": [50, 100, 300]},
        ),
    }


def fit_models(train: pd.DataFrame, n_splits: int = 4, return_searches: bool = False):
    """
    Tune every candidate with TimeSeriesSplit on the training period.
    TimeSeriesSplit always validates on data AFTER the data it trained on.
    Score = ROC AUC (how well the model ranks winners above losers).
    """
    X, y = train[FEATURE_COLS + CATEGORICAL_COLS], train["label"].astype(int)
    fitted, searches = {}, {}
    for name, (pipe, grid) in model_candidates().items():
        search = GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=n_splits),
                              scoring="roc_auc", n_jobs=-1)
        search.fit(X, y)
        fitted[name], searches[name] = search.best_estimator_, search
        print(f"{name:18s} CV AUC = {search.best_score_:.3f}  best params = {search.best_params_}")
    return (fitted, searches) if return_searches else fitted


def predict_p(model, df: pd.DataFrame) -> np.ndarray:
    """Predicted probability that each trade is profitable."""
    return model.predict_proba(df[FEATURE_COLS + CATEGORICAL_COLS])[:, 1]


def compare_auc(models: dict, val: pd.DataFrame) -> pd.Series:
    """Validation AUC of each model (0.5 = random guessing)."""
    return pd.Series({name: roc_auc_score(val["label"], predict_p(m, val))
                      for name, m in models.items()}).sort_values(ascending=False)


# =====================================================================
# 3. Decision threshold (chosen on validation only)
# =====================================================================

def add_scores(df: pd.DataFrame, model) -> pd.DataFrame:
    """Add p (win probability) and ev (expected value in R) to a copy of df."""
    out = df.copy()
    out["p"] = predict_p(model, out)
    # Trader's equation with risk = 1R: EV = p * reward/risk - (1 - p) * 1
    out["ev"] = out["p"] * out["planned_rr"] - (1 - out["p"])
    return out


def threshold_table(scored: pd.DataFrame, rule: str = "p") -> pd.DataFrame:
    """
    For a range of thresholds, what happens if we only take trades above it?
    rule = "p"  : take the trade if p  >= threshold
    rule = "ev" : take the trade if ev >= threshold
    """
    col = scored[rule]
    thresholds = np.unique(np.quantile(col, np.linspace(0, 0.9, 19)))
    rows = []
    for th in thresholds:
        kept = scored[col >= th]
        m = baseline_metrics(kept)
        rows.append({"threshold": th, "kept_share": len(kept) / len(scored), **m.to_dict()})
    return pd.DataFrame(rows)


def pick_threshold(table: pd.DataFrame, min_share: float = 0.25) -> float:
    """Best average R among thresholds that keep at least min_share of trades."""
    ok = table[table["kept_share"] >= min_share]
    return float(ok.loc[ok["avg_r"].idxmax(), "threshold"])


# =====================================================================
# 4. Test-period comparison and interpretation
# =====================================================================

def compare_on_test(test_scored: pd.DataFrame, rule: str, threshold: float) -> pd.DataFrame:
    """Baseline (take everything) vs ML filter, on the test period only."""
    kept = test_scored[test_scored[rule] >= threshold]
    return pd.DataFrame({
        "All signals (baseline)": baseline_metrics(test_scored),
        f"ML filter ({rule} >= {threshold:.2f})": baseline_metrics(kept),
    })


def plot_test_equity(test_scored: pd.DataFrame, rule: str, threshold: float, ax=None):
    """Cumulative R on the test period: baseline vs ML-filtered trades."""
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    for label, t in [("All signals", test_scored),
                     ("ML filter", test_scored[test_scored[rule] >= threshold])]:
        t = t.sort_values("exit_date")
        ax.plot(t["exit_date"], t["r_multiple"].cumsum(), label=f"{label} ({len(t)} trades)")
    ax.axhline(0, color="#888780", linewidth=0.8)
    ax.set_title("Test period: cumulative R")
    ax.set_ylabel("Cumulative R")
    ax.legend()
    return ax


def feature_importance(model, val: pd.DataFrame, n_repeats: int = 20,
                       method: str = "A") -> pd.Series:
    """
    Permutation importance on the validation set: shuffle one feature at a time
    and measure how much the score drops. Bigger drop = the model relies on it more.
    Method A (classifier): score = AUC.  Method B (regressor): score = Spearman rank correlation.
    """
    X = val[FEATURE_COLS + CATEGORICAL_COLS]
    if method == "A":
        y, scoring = val["label"].astype(int), "roc_auc"
    else:
        y, scoring = val["r_multiple"], SPEARMAN
    r = permutation_importance(model, X, y, scoring=scoring,
                               n_repeats=n_repeats, random_state=42, n_jobs=-1)
    return pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)


def plot_importance(imp: pd.Series, top: int = 15, ax=None):
    ax = ax or plt.subplots(figsize=(7, 5))[1]
    imp.head(top)[::-1].plot.barh(ax=ax, color="#7F77DD")
    ax.set_title("Permutation importance (validation)")
    ax.set_xlabel("Score drop when the feature is shuffled")
    return ax


# =====================================================================
# Method B: predict the R of each trade directly (regression)
# =====================================================================
#
# Why: the classifier (method A) is good at picking trades that WIN, but those
# are often trades with a close target that win small. Method B predicts HOW MUCH
# a trade makes (its R multiple), so it ranks trades by expected profit directly.

def _spearman(y_true, y_pred) -> float:
    """
    Rank correlation: do trades with higher predicted R really earn more?
    A model that predicts the same value for every trade has no ranking at all,
    so it scores 0 (scipy would return NaN, which breaks the grid search).
    """
    if np.std(y_pred) == 0:
        return 0.0
    rho = spearmanr(y_true, y_pred).correlation
    return 0.0 if np.isnan(rho) else float(rho)

SPEARMAN = make_scorer(_spearman)

R_CLIP = (-3, 6)   # cap extreme R values so a few outliers don't dominate training


def regressor_candidates() -> dict:
    return {
        "ridge": (
            Pipeline([("prep", _preprocessor(scale=True)), ("model", Ridge())]),
            {"model__alpha": [1.0, 10.0, 100.0]},
        ),
        "random_forest_reg": (
            Pipeline([("prep", _preprocessor(scale=False)),
                      ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))]),
            {"model__max_depth": [3, 5], "model__min_samples_leaf": [50, 100]},
        ),
        "gradient_boosting_reg": (
            Pipeline([("prep", _preprocessor(scale=False)),
                      ("model", GradientBoostingRegressor(loss="huber", subsample=0.8,
                                                          random_state=42))]),
            {"model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3],
             "model__n_estimators": [100, 300]},
        ),
    }


def fit_regressors(train: pd.DataFrame, n_splits: int = 4, return_searches: bool = False):
    """Same idea as fit_models, but the target is r_multiple and the score is Spearman."""
    X = train[FEATURE_COLS + CATEGORICAL_COLS]
    y = train["r_multiple"].clip(*R_CLIP)
    fitted, searches = {}, {}
    for name, (pipe, grid) in regressor_candidates().items():
        search = GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=n_splits),
                              scoring=SPEARMAN, n_jobs=-1)
        search.fit(X, y)
        fitted[name], searches[name] = search.best_estimator_, search
        print(f"{name:22s} CV Spearman = {search.best_score_:.3f}  best params = {search.best_params_}")
    return (fitted, searches) if return_searches else fitted


def compare_spearman(models: dict, val: pd.DataFrame) -> pd.Series:
    """Validation rank correlation between predicted and actual R (0 = no skill)."""
    X = val[FEATURE_COLS + CATEGORICAL_COLS]
    return pd.Series({name: _spearman(val["r_multiple"], m.predict(X))
                      for name, m in models.items()}).sort_values(ascending=False)


def add_pred_r(df: pd.DataFrame, model) -> pd.DataFrame:
    """Add pred_r (predicted R multiple) to a copy of df."""
    out = df.copy()
    out["pred_r"] = model.predict(out[FEATURE_COLS + CATEGORICAL_COLS])
    return out


# =====================================================================
# Statistical inference on R
# =====================================================================

def mean_r_ci(r, n_boot: int = 10000, seed: int = 42) -> pd.Series:
    """
    Is the average R different from zero?
    t-test (assumes roughly independent trades) plus a bootstrap 95% CI
    (resample trades with replacement, recompute the mean, take the 2.5/97.5 percentiles).
    """
    from scipy import stats
    r = np.asarray(pd.Series(r).dropna(), dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(r, size=(n_boot, len(r)), replace=True).mean(axis=1)
    t, p = stats.ttest_1samp(r, 0.0)
    return pd.Series({"n": len(r), "mean_r": r.mean(), "std_r": r.std(ddof=1),
                      "t_stat": t, "p_value": p,
                      "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)})


def bootstrap_lift_samples(scored: pd.DataFrame, rule: str, threshold: float,
                           n_boot: int = 10000, seed: int = 42) -> np.ndarray:
    """
    Resample the period's trades with replacement; in each resample compute
    mean R of the kept trades minus mean R of all trades.
    """
    r = scored["r_multiple"].to_numpy(float)
    keep = (scored[rule] >= threshold).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(r), size=(n_boot, len(r)))
    rb, kb = r[idx], keep[idx]
    return (rb * kb).sum(1) / np.maximum(kb.sum(1), 1) - rb.mean(1)


def bootstrap_lift(scored: pd.DataFrame, rule: str, threshold: float,
                   n_boot: int = 10000, seed: int = 42) -> pd.Series:
    """Does the filter beat taking every trade? Lift with a bootstrap 95% CI."""
    r = scored["r_multiple"].to_numpy(float)
    keep = (scored[rule] >= threshold).to_numpy()
    lift = bootstrap_lift_samples(scored, rule, threshold, n_boot, seed)
    return pd.Series({"lift_mean_r": r[keep].mean() - r.mean(),
                      "ci_low": np.percentile(lift, 2.5), "ci_high": np.percentile(lift, 97.5),
                      "p_lift_le_0": (lift <= 0).mean()})


def cv_table(searches: dict) -> pd.DataFrame:
    """
    Every parameter combination tried, with its mean and spread across the CV folds.
    Use it to check two things:
      - is the best value at the EDGE of the grid? (then the grid may need extending)
      - is the best clearly better than the rest, or within the fold-to-fold noise (std)?
    """
    rows = []
    for name, search in searches.items():
        r = search.cv_results_
        for params, mean, std, rank in zip(r["params"], r["mean_test_score"],
                                           r["std_test_score"], r["rank_test_score"]):
            short = {k.replace("model__", ""): v for k, v in params.items()}
            rows.append({"model": name, "params": short, "cv_mean": mean,
                         "cv_std": std, "rank": rank})
    return (pd.DataFrame(rows).sort_values(["model", "rank"])
            .reset_index(drop=True).round({"cv_mean": 3, "cv_std": 3}))
