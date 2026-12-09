"""
model_lab.py — rule filters, extra indicators and Group 2 Model 2 (BANA 212, Group B2)

What it adds on top of Group 2 Model 1 (the frozen gradient-boosting filter):

  Rule filters (simple, decided before looking at results)
    long_only      : take long signals only
    min_risk_atr   : skip signals whose stop distance (signal-bar range) is < x ATR
    spy_trend      : longs only when SPY is above its 50-day EMA, shorts only when below

  More indicators, all known at the signal close (direction-adjusted where it matters)
    RSI14, ADX14, MACD histogram, Bollinger %B, distance to EMA50/EMA200, EMA50 slope,
    20/60-day return vs SPY, 20-day return vs the stock's sector, distance to the 52-week
    high/low, ATR percentile (1 year), volume trend, VIX level and 5-day change,
    plus the project's streak and signal-bar features.

  Group 2 Model 2
    * predicts three outcomes (target / stop / time exit) instead of "net return > 0"
    * calibrated probabilities (sigmoid calibration inside the training window)
    * EV = P(target) x (reward/risk - cost) + P(stop) x avg stop R + P(time) x avg time-exit R
      (the average stop and time-exit R come from the training window, so gaps and costs count)
    * optional feature selection: the top 12 features by permutation importance on the
      latest part of each training window
    * walk-forward: refit every 6 months on trades that had CLOSED before the refit date,
      then score the next 6 months. Take a trade when EV > 0 (no tuned cut-off).

  Comparisons scored the same walk-forward way
    * Model 1 method: label = net return > 0, uncalibrated p, EV = p x RR - (1 - p)
    * Model 2-R: predicts R directly (gradient-boosting regression), take if predicted R > 0
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import rule_lab as rl

TICK = rl.TICK
PERIOD_GROUPS = [
    ("Pre-2021 (new hold-out)", "2010-01-01", "2020-12-31"),
    ("2021 – Jun 2025 (used in the project)", "2021-01-01", "2025-06-30"),
    ("Test Jul 2025 – Nov 2026 (already seen)", "2025-07-01", "2026-11-30"),
    ("Fresh (after Nov 2026)", "2026-12-01", "2100-01-01"),
]


# =====================================================================
# 1. Market context and rule filters
# =====================================================================

def market_table(spy: pd.DataFrame, vix: pd.DataFrame) -> pd.DataFrame:
    spy = spy.sort_values("date")[["date", "close"]].rename(columns={"close": "spy_close"}).copy()
    spy["spy_ema50"] = spy["spy_close"].ewm(span=50, adjust=False).mean()
    spy["spy_above_ema50"] = (spy["spy_close"] > spy["spy_ema50"]).astype(int)
    spy["spy_ret_20d"] = spy["spy_close"].pct_change(20)
    spy["spy_ret_60d"] = spy["spy_close"].pct_change(60)
    vix = vix.sort_values("date")[["date", "close"]].rename(columns={"close": "vix_level"}).copy()
    vix["vix_chg_5d"] = vix["vix_level"].pct_change(5)
    return pd.merge_asof(spy, vix, on="date", direction="backward")


def apply_filters(signals: pd.DataFrame, market: pd.DataFrame, long_only: bool = True,
                  min_risk_atr: float = 0.5, spy_trend: bool = True) -> pd.DataFrame:
    s = signals.copy()
    s["risk_atr"] = (s["high"] - s["low"] + 2 * TICK) / s["atr14"]
    keep = pd.Series(True, index=s.index)
    if long_only:
        keep &= s["direction"] == "long"
    if min_risk_atr and min_risk_atr > 0:
        keep &= s["risk_atr"] >= min_risk_atr
    if spy_trend:
        m = pd.merge_asof(s[["signal_date"]].reset_index().sort_values("signal_date"),
                          market[["date", "spy_above_ema50"]], left_on="signal_date",
                          right_on="date", direction="backward").set_index("index")["spy_above_ema50"]
        m = m.reindex(s.index)
        keep &= ((s["direction"] == "long") & (m == 1)) | ((s["direction"] == "short") & (m == 0))
    return s[keep].drop(columns="risk_atr").reset_index(drop=True)


# =====================================================================
# 2. Features (one row per signal, known at the signal close)
# =====================================================================

def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down.replace(0, np.nan))


def _adx(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.Series:
    up, dn = h.diff(), -l.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(plus_dm, index=h.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    mdi = 100 * pd.Series(minus_dm, index=h.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def build_features(signals: pd.DataFrame, ind: pd.DataFrame, market: pd.DataFrame,
                   universe: pd.DataFrame) -> pd.DataFrame:
    """Indicators at the signal bar, computed one ticker at a time to keep memory low."""
    sig = signals.copy()
    sig["dsign"] = np.where(sig["direction"] == "long", 1, -1)
    rows, ret20_by_ticker = [], {}
    sig_by_ticker = {t: g for t, g in sig.groupby("ticker")}

    for t, g in ind.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        c, h, l, o, v = g["close"], g["high"], g["low"], g["open"], g["volume"]
        ret20 = c.pct_change(20)
        ret20_by_ticker[t] = pd.Series(ret20.to_numpy(), index=g["date"].to_numpy())
        if t not in sig_by_ticker:
            continue
        ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
        ema50, ema200 = c.ewm(span=50, adjust=False).mean(), c.ewm(span=200, adjust=False).mean()
        atr = g["atr14"]
        tbl = pd.DataFrame({
            "rsi14": _rsi(c), "adx14": _adx(h, l, c),
            "macd_hist_atr": (macd - macd.ewm(span=9, adjust=False).mean()) / atr,
            "bb_pctb": (c - (ma20 - 2 * sd20)) / (4 * sd20),
            "dist_ema50_atr": (c - ema50) / atr, "dist_ema200_atr": (c - ema200) / atr,
            "ema50_slope_atr": (ema50 - ema50.shift(10)) / atr,
            "ret20": ret20, "ret60": c.pct_change(60),
            "hi52_atr": (h.rolling(252, min_periods=120).max() - c) / atr,
            "lo52_atr": (c - l.rolling(252, min_periods=120).min()) / atr,
            "atr_pct": atr / c,
            "atr_pct_rank": (atr / c).rolling(252, min_periods=120).rank(pct=True),
            "vol_trend": v.rolling(5).mean() / v.rolling(50).mean(),
            "volume_ratio": v / v.shift(1).rolling(20).mean(),
            "ema20_slope_atr": (g["ema20"] - g["ema20"].shift(5)) / atr,
        })
        pos_of = pd.Series(np.arange(len(g)), index=g["date"].to_numpy())
        H, L, O, C = h.to_numpy(), l.to_numpy(), o.to_numpy(), c.to_numpy()
        E, A = g["ema20"].to_numpy(), atr.to_numpy()

        for s in sig_by_ticker[t].itertuples(index=False):
            if s.signal_date not in pos_of.index:
                continue
            p = int(pos_of[s.signal_date])
            n = int(s.streak_len)
            d = int(s.dsign)
            a = A[p]
            if p - n < 0 or not np.isfinite(a) or a <= 0:
                continue
            sh, sl, sc, se = H[p - n:p], L[p - n:p], C[p - n:p], E[p - n:p]
            rng = H[p] - L[p]
            if d == 1:
                extreme, ext_i = sh.max(), int(sh.argmax())
                entry, stop = H[p] + TICK, L[p] - TICK
                close_pos = (C[p] - L[p]) / rng if rng > 0 else 0.5
                tail_with = (min(O[p], C[p]) - L[p]) / rng if rng > 0 else 0
                tail_against = (H[p] - max(O[p], C[p])) / rng if rng > 0 else 0
                max_dist = (sl - se).max() / a
                pullback = (extreme - L[p]) / a
            else:
                extreme, ext_i = sl.min(), int(sl.argmin())
                entry, stop = L[p] - TICK, H[p] + TICK
                close_pos = (H[p] - C[p]) / rng if rng > 0 else 0.5
                tail_with = (H[p] - max(O[p], C[p])) / rng if rng > 0 else 0
                tail_against = (min(O[p], C[p]) - L[p]) / rng if rng > 0 else 0
                max_dist = (se - sh).max() / a
                pullback = (H[p] - extreme) / a
            risk = abs(entry - stop)
            x = tbl.iloc[p]
            rows.append({
                "ticker": t, "signal_date": s.signal_date, "direction": s.direction,
                # project-style streak and signal-bar features
                "streak_len": n, "max_dist_atr": max_dist, "pullback_depth_atr": pullback,
                "bars_since_extreme": n - 1 - ext_i, "streak_return": (sc[-1] / sc[0] - 1) * d,
                "body_ratio": abs(C[p] - O[p]) / rng if rng > 0 else 0, "close_position": close_pos,
                "tail_with": tail_with, "tail_against": tail_against,
                "signal_range_atr": rng / a, "signal_with_trade": int((C[p] - O[p]) * d > 0),
                "signal_gap_atr": (O[p] - C[p - 1]) / a * d if p > 0 else 0,
                "risk_atr": risk / a, "reward_atr_extreme": abs(extreme - entry) / a,
                "rr_extreme": abs(extreme - entry) / risk if risk > 0 else np.nan,
                "ema20_slope_atr": x["ema20_slope_atr"] * d,
                # new indicators (direction-adjusted: larger = more in favour of the trade)
                "rsi14_dir": (x["rsi14"] - 50) * d, "adx14": x["adx14"],
                "macd_hist_atr_dir": x["macd_hist_atr"] * d,
                "bb_pctb_dir": x["bb_pctb"] if d == 1 else 1 - x["bb_pctb"],
                "dist_ema50_atr_dir": x["dist_ema50_atr"] * d, "dist_ema200_atr_dir": x["dist_ema200_atr"] * d,
                "ema50_slope_atr_dir": x["ema50_slope_atr"] * d,
                "ret20_dir": x["ret20"] * d, "ret60_dir": x["ret60"] * d,
                "room_52w_atr": x["hi52_atr"] if d == 1 else x["lo52_atr"],
                "atr_pct": x["atr_pct"], "atr_pct_rank": x["atr_pct_rank"],
                "vol_trend": x["vol_trend"], "volume_ratio": x["volume_ratio"],
                "_ret20": x["ret20"], "_ret60": x["ret60"], "_d": d,
            })

    f = pd.DataFrame(rows)
    if f.empty:
        return f
    # market context
    f = pd.merge_asof(f.sort_values("signal_date"), market, left_on="signal_date",
                      right_on="date", direction="backward").drop(columns="date")
    f["spy_trend_with_trade"] = np.where(f["_d"] == 1, f["spy_above_ema50"], 1 - f["spy_above_ema50"])
    f["rs_spy_20d_dir"] = (f["_ret20"] - f["spy_ret_20d"]) * f["_d"]
    f["rs_spy_60d_dir"] = (f["_ret60"] - f["spy_ret_60d"]) * f["_d"]
    f["spy_ret_20d_dir"] = f["spy_ret_20d"] * f["_d"]
    # sector relative strength: stock 20-day return minus the sector median on that day
    f = f.merge(universe[["ticker", "sector"]], on="ticker", how="left")
    wide = pd.DataFrame(ret20_by_ticker)
    sec = universe.set_index("ticker")["sector"]
    med = {s_: wide[[t for t in cols if t in wide.columns]].median(axis=1)
           for s_, cols in sec.groupby(sec).groups.items()}
    look = [med[s_].get(dt, np.nan) if s_ in med else np.nan for s_, dt in zip(f["sector"], f["signal_date"])]
    f["rs_sector_20d_dir"] = (f["_ret20"] - np.array(look, dtype=float)) * f["_d"]
    f["is_long"] = (f["_d"] == 1).astype(int)
    drop = ["_ret20", "_ret60", "_d", "spy_close", "spy_ema50", "spy_ret_60d"]
    return f.drop(columns=[c for c in drop if c in f.columns]).sort_values(["signal_date", "ticker"]).reset_index(drop=True)


FEATURES = [
    "streak_len", "max_dist_atr", "pullback_depth_atr", "bars_since_extreme", "streak_return",
    "body_ratio", "close_position", "tail_with", "tail_against", "signal_range_atr",
    "signal_with_trade", "signal_gap_atr", "risk_atr", "reward_atr_extreme", "rr_extreme",
    "ema20_slope_atr", "rsi14_dir", "adx14", "macd_hist_atr_dir", "bb_pctb_dir",
    "dist_ema50_atr_dir", "dist_ema200_atr_dir", "ema50_slope_atr_dir", "ret20_dir", "ret60_dir",
    "room_52w_atr", "atr_pct", "atr_pct_rank", "vol_trend", "volume_ratio",
    "spy_above_ema50", "spy_trend_with_trade", "spy_ret_20d", "spy_ret_20d_dir",
    "rs_spy_20d_dir", "rs_spy_60d_dir", "rs_sector_20d_dir", "vix_level", "vix_chg_5d", "is_long",
]
NEW_INDICATORS = {"rsi14_dir", "adx14", "macd_hist_atr_dir", "bb_pctb_dir", "dist_ema50_atr_dir",
                  "dist_ema200_atr_dir", "ema50_slope_atr_dir", "ret20_dir", "ret60_dir", "room_52w_atr",
                  "atr_pct_rank", "vol_trend", "rs_spy_20d_dir", "rs_spy_60d_dir", "rs_sector_20d_dir",
                  "vix_chg_5d"}


# =====================================================================
# 3. Dataset: features + simulated outcomes
# =====================================================================

def make_dataset(signals, ind, market, universe, target_r=None):
    trades = rl.simulate(signals, ind, target_r)
    trades = trades[trades["status"] == "filled"].copy()
    trades["outcome"] = trades["exit_reason"].replace({"same_bar": "stop"})
    feats = build_features(signals, ind, market, universe)
    keep = ["ticker", "signal_date", "direction", "exit_date", "exit_reason", "outcome",
            "planned_rr", "cost_r", "r_multiple", "r_net"]
    data = feats.merge(trades[keep], on=["ticker", "signal_date", "direction"], how="inner")
    # the reward/risk of the rule actually traded (fixed target -> constant)
    data["rr_rule"] = data["planned_rr"]
    return data.sort_values("signal_date").reset_index(drop=True)


# =====================================================================
# 4. Walk-forward models
# =====================================================================

def _hgb_clf():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(learning_rate=0.08, max_iter=100, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def _hgb_reg():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(learning_rate=0.08, max_iter=100, max_leaf_nodes=15,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def _select_features(train: pd.DataFrame, feats: list[str], top_k: int = 12) -> list[str]:
    """Permutation importance on the latest 25% of the training window (time order kept)."""
    from sklearn.inspection import permutation_importance
    cut = int(len(train) * 0.75)
    fit, hold = train.iloc[:cut], train.iloc[cut:]
    if hold["outcome"].nunique() < 2 or fit["outcome"].nunique() < 2:
        return feats
    m = _hgb_clf().fit(fit[feats], fit["outcome"])
    imp = permutation_importance(m, hold[feats], hold["outcome"], n_repeats=2, random_state=0,
                                 scoring="neg_log_loss")
    order = pd.Series(imp.importances_mean, index=feats).sort_values(ascending=False)
    return order.index[:top_k].tolist()


def walk_forward(data: pd.DataFrame, first_pred: str = "2013-01-01", step_months: int = 6,
                 min_train: int = 400, select_features: bool = True, progress=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (scored rows, feature-selection log)."""
    from sklearn.calibration import CalibratedClassifierCV

    feats = FEATURES
    starts = pd.date_range(first_pred, data["signal_date"].max() + pd.DateOffset(months=step_months),
                           freq=f"{step_months}MS")
    out, chosen_log = [], []
    for i, t0 in enumerate(starts[:-1]):
        t1 = starts[i + 1]
        train = data[data["exit_date"] < t0]                       # only trades already closed
        pred = data[(data["signal_date"] >= t0) & (data["signal_date"] < t1)]
        if progress:
            progress(i + 1, len(starts) - 1)
        if pred.empty or len(train) < min_train or train["outcome"].nunique() < 3:
            continue
        use = _select_features(train, feats) if select_features else feats
        chosen_log.append({"window_start": t0, "n_train": len(train), "features": use})

        # Model 2: three outcomes, calibrated, EV from real class payoffs
        clf = CalibratedClassifierCV(_hgb_clf(), method="sigmoid", cv=3).fit(train[use], train["outcome"])
        proba = pd.DataFrame(clf.predict_proba(pred[use]), columns=clf.classes_, index=pred.index)
        m_stop = train.loc[train["outcome"] == "stop", "r_net"].mean()
        m_time = train.loc[train["outcome"] == "time", "r_net"].mean()
        ev2 = (proba.get("target", 0) * (pred["rr_rule"] - pred["cost_r"])
               + proba.get("stop", 0) * m_stop + proba.get("time", 0) * m_time)

        # Model 1 method: win/lose label, uncalibrated p, EV = p*RR - (1-p)
        y1 = (train["r_net"] > 0).astype(int)
        m1 = _hgb_clf().fit(train[use], y1)
        p1 = m1.predict_proba(pred[use])[:, 1]
        ev1 = p1 * pred["rr_rule"] - (1 - p1)

        # Model 2-R: predict R after costs directly
        reg = _hgb_reg().fit(train[use], train["r_net"])
        pr = reg.predict(pred[use])

        part = pred[["ticker", "signal_date", "direction", "outcome", "r_net", "rr_rule"]].copy()
        part["p_target"] = proba.get("target", np.nan)
        part["p_stop"] = proba.get("stop", np.nan)
        part["ev_model2"], part["ev_model1"], part["pred_r_model2r"] = ev2, ev1, pr
        part["window"] = t0
        out.append(part)
    scored = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return scored, pd.DataFrame(chosen_log)


# =====================================================================
# 5. Results
# =====================================================================

STRATEGIES = {
    "All signals (after filters)": None,
    "Model 1 method (win/lose, EV > 0)": "ev_model1",
    "Model 2 (3 outcomes, calibrated EV > 0)": "ev_model2",
    "Model 2-R (predicted R > 0)": "pred_r_model2r",
}


def _period(dates: pd.Series) -> pd.Series:
    out = pd.Series(None, index=dates.index, dtype=object)
    for name, a, b in PERIOD_GROUPS:
        out[(dates >= a) & (dates <= b)] = name
    return out


def results_table(scored: pd.DataFrame) -> pd.DataFrame:
    s = scored.copy()
    s["period"] = _period(s["signal_date"])
    rows = []
    for name, _, _ in PERIOD_GROUPS:
        g = s[s["period"] == name]
        if g.empty:
            continue
        for strat, col in STRATEGIES.items():
            k = g if col is None else g[g[col] > 0]
            rows.append({"Period": name, "Strategy": strat, "Trades": len(k),
                         "Share taken": len(k) / len(g),
                         "Win rate": (k["r_net"] > 0).mean() if len(k) else np.nan,
                         "Avg R (after costs)": k["r_net"].mean() if len(k) else np.nan,
                         "Total R (after costs)": k["r_net"].sum()})
    return pd.DataFrame(rows)


def lift_ci(scored: pd.DataFrame, col: str, period: str, n_boot: int = 2000, seed: int = 0) -> pd.Series:
    """Avg R of the trades the model takes minus avg R of all trades, with a 95% CI from a
    bootstrap that resamples whole signal DATES (same-day trades are correlated)."""
    s = scored.copy()
    s["period"] = _period(s["signal_date"])
    g = s[s["period"] == period]
    if g.empty or (g[col] > 0).sum() == 0:
        return pd.Series({"lift": np.nan, "lo": np.nan, "hi": np.nan, "n_dates": 0})
    by_day = g.groupby("signal_date").apply(
        lambda d: pd.Series({"sum_all": d["r_net"].sum(), "n_all": len(d),
                             "sum_k": d.loc[d[col] > 0, "r_net"].sum(), "n_k": (d[col] > 0).sum()}),
        include_groups=False)
    arr = by_day.to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    tot = arr[idx].sum(axis=1)
    lifts = tot[:, 2] / np.maximum(tot[:, 3], 1) - tot[:, 0] / tot[:, 1]
    point = arr[:, 2].sum() / max(arr[:, 3].sum(), 1) - arr[:, 0].sum() / arr[:, 1].sum()
    return pd.Series({"lift": point, "lo": np.percentile(lifts, 2.5), "hi": np.percentile(lifts, 97.5),
                      "n_dates": len(arr)})


def feature_counts(chosen_log: pd.DataFrame) -> pd.DataFrame:
    """How often each feature was picked across the walk-forward windows."""
    if chosen_log.empty:
        return pd.DataFrame(columns=["Feature", "Windows picked", "Share", "New indicator"])
    counts = pd.Series([f for fs in chosen_log["features"] for f in fs]).value_counts()
    df = counts.rename_axis("Feature").reset_index(name="Windows picked")
    df["Share"] = df["Windows picked"] / len(chosen_log)
    df["New indicator"] = df["Feature"].isin(NEW_INDICATORS)
    return df


def score_newest(data, log, filtered, ind, market, universe, target_r=None, n_sessions=5):
    """Fit Model 2 on every closed trade and score signals from the last n_sessions days.
    Paper only — not advice."""
    from sklearn.calibration import CalibratedClassifierCV

    last = np.sort(ind["date"].unique())[-n_sessions:]
    recent = filtered[filtered["signal_date"].isin(last)]
    if recent.empty or data.empty:
        return pd.DataFrame()
    feats = build_features(recent, ind, market, universe)
    if feats.empty:
        return feats
    use = log["features"].iloc[-1] if not log.empty else FEATURES
    clf = CalibratedClassifierCV(_hgb_clf(), method="sigmoid", cv=3).fit(data[use], data["outcome"])
    proba = pd.DataFrame(clf.predict_proba(feats[use]), columns=clf.classes_, index=feats.index)
    rr = feats["rr_extreme"] if target_r is None else pd.Series(target_r, index=feats.index)
    entry = recent.set_index(["ticker", "signal_date"])
    keyed = feats.set_index(["ticker", "signal_date"]).index
    e = np.where(entry.loc[keyed, "direction"].to_numpy() == "long",
                 entry.loc[keyed, "high"].to_numpy() + TICK, entry.loc[keyed, "low"].to_numpy() - TICK)
    s = np.where(entry.loc[keyed, "direction"].to_numpy() == "long",
                 entry.loc[keyed, "low"].to_numpy() - TICK, entry.loc[keyed, "high"].to_numpy() + TICK)
    cost_r = rl.COST * e / np.abs(e - s)
    m_stop = data.loc[data["outcome"] == "stop", "r_net"].mean()
    m_time = data.loc[data["outcome"] == "time", "r_net"].mean()
    ev = proba.get("target", 0) * (rr - cost_r) + proba.get("stop", 0) * m_stop + proba.get("time", 0) * m_time
    out = feats[["signal_date", "ticker", "direction"]].copy()
    out["entry_order"], out["stop_1R"] = e, s
    out["reward_risk"] = rr.to_numpy()
    out["p_target"] = proba.get("target", np.nan).to_numpy()
    out["p_stop"] = proba.get("stop", np.nan).to_numpy()
    out["ev_model2_R"] = np.asarray(ev)
    out["model2_says"] = np.where(out["ev_model2_R"] > 0, "take (paper)", "skip")
    return out.sort_values("ev_model2_R", ascending=False)


def run_all(ind, signals, spy, vix, universe, long_only=True, min_risk_atr=0.5, spy_trend=True,
            target_r=None, select_features=True, progress=None):
    market = market_table(spy, vix)
    filtered = apply_filters(signals, market, long_only, min_risk_atr, spy_trend)
    data = make_dataset(filtered, ind, market, universe, target_r)
    scored, log = walk_forward(data, select_features=select_features, progress=progress)
    newest = score_newest(data, log, filtered, ind, market, universe, target_r)
    return {"n_signals": len(signals), "n_filtered": len(filtered), "data": data,
            "scored": scored, "log": log, "newest": newest}


def filter_effect(signals, ind, spy, vix, target_r=None) -> pd.DataFrame:
    """Adds one filter at a time (rules only, no model), avg R after costs by period."""
    market = market_table(spy, vix)
    steps = [("No filters", dict(long_only=False, min_risk_atr=0, spy_trend=False)),
             ("+ long only", dict(long_only=True, min_risk_atr=0, spy_trend=False)),
             ("+ stop ≥ 0.5 ATR", dict(long_only=True, min_risk_atr=0.5, spy_trend=False)),
             ("+ SPY above EMA50", dict(long_only=True, min_risk_atr=0.5, spy_trend=True))]
    rows = []
    for name, kw in steps:
        tr = rl.simulate(apply_filters(signals, market, **kw), ind, target_r)
        tr = tr[tr["status"] == "filled"].copy()
        tr["pg"] = _period(tr["signal_date"])
        for pname, _, _ in PERIOD_GROUPS:
            g = tr[tr["pg"] == pname]
            if len(g):
                rows.append({"Filters": name, "Period": pname, "Trades": len(g),
                             "Win rate": (g["r_net"] > 0).mean(), "Avg R (after costs)": g["r_net"].mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 20)
    ind, signals, spy, vix, universe = rl.build_dataset(progress=lambda i, n: print(f"downloaded {i}/{n}"))
    print(filter_effect(signals, ind, spy, vix).round(3).to_string(index=False))
    res = run_all(ind, signals, spy, vix, universe, progress=lambda i, n: print(f"window {i}/{n}"))
    print(results_table(res["scored"]).round(3).to_string(index=False))
    for p in [PERIOD_GROUPS[0][0], PERIOD_GROUPS[2][0]]:
        print(p, lift_ci(res["scored"], "ev_model2", p).round(3).to_dict())
    print(feature_counts(res["log"]).head(15).to_string(index=False))
