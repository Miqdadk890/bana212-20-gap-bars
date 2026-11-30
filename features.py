"""
features.py — one row of features per signal

Golden rule: every feature uses ONLY data up to and including the signal date.
(Ask for each one: "At the close of the signal bar, could I know this number?")

Direction adjustment
--------------------
Longs and shorts are mirror images. To let one model learn from both, many
features are "direction-adjusted": we multiply by d = +1 (long) or -1 (short),
or swap high/low, so that LARGER values mean the same thing for both sides
(e.g. close_position = 1 means "closed at the best end of the bar for this trade").

Inputs
------
signals : output of strategy.find_signals()
          columns: ticker, signal_date, direction, event, streak_len,
                   open, high, low, close, ema20, atr14
ind     : output of strategy.add_indicators() (price table with ema20, atr14, ...)
market  : output of build_market_features() below (SPY / VIX by date)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TICK = 0.01  # $0.01 offset used for entry and stop orders


# =====================================================================
# Market context (SPY and VIX)
# =====================================================================

def build_market_features(spy: pd.DataFrame, vix: pd.DataFrame,
                          ema_span: int = 50, ret_window: int = 20) -> pd.DataFrame:
    """
    Daily market-context table, one row per date.

    spy, vix : long-format price tables (date, ticker, open, high, low, close, volume)
               for SPY and ^VIX, e.g. from strategy.load_prices(["SPY"]).
               (VIX is an index with zero volume, so do NOT run clean_prices on it.)

    Returns columns: date, spy_above_ema50, spy_ret_20d, vix_level
    """
    spy = spy.sort_values("date")[["date", "close"]].copy()
    spy_ema = spy["close"].ewm(span=ema_span, adjust=False).mean()
    spy["spy_above_ema50"] = (spy["close"] > spy_ema).astype(int)
    # % change over the last 20 trading days: today vs 20 rows earlier
    spy["spy_ret_20d"] = spy["close"] / spy["close"].shift(ret_window) - 1

    vix = vix.sort_values("date")[["date", "close"]].rename(columns={"close": "vix_level"})

    # merge_asof with direction="backward" takes the latest VIX value ON OR BEFORE
    # each SPY date. It never looks forward, so it cannot leak future data.
    market = pd.merge_asof(spy.drop(columns="close"), vix, on="date", direction="backward")
    return market


# =====================================================================
# Per-signal features
# =====================================================================

def _safe_div(a: float, b: float) -> float:
    """a / b, but NaN instead of an error / infinity when b is 0 or missing."""
    if b is None or pd.isna(b) or b == 0:
        return np.nan
    return a / b


def compute_signal_features(signals: pd.DataFrame, ind: pd.DataFrame,
                            recent_n: int = 5, big_bar_atr: float = 0.6,
                            vol_window: int = 20, slope_lag: int = 5,
                            target_frac: float = 1.0) -> pd.DataFrame:
    """
    One row of features per real signal (event == "signal"; gap-throughs are skipped).

    Parameters
    ----------
    recent_n    : how many of the last streak bars count as "recent" (climax features)
    big_bar_atr : a "big trend bar" has a body >= big_bar_atr * ATR in the trade direction
    vol_window  : days used for the average volume in volume_ratio
    slope_lag   : EMA slope = EMA today minus EMA slope_lag days ago
    target_frac : target = entry + target_frac * (streak extreme - entry);
                  1.0 = Brooks's original target (the streak extreme)

    Returns one row per signal, keyed by (ticker, signal_date, direction).
    """
    sig = signals[signals["event"] == "signal"]

    # Split the price table into one small table per ticker, indexed by
    # position 0..n-1, plus a lookup {date -> position}. Looking up rows by
    # position makes "the 24 bars before the signal" easy: g.iloc[pos-24:pos].
    ind = ind.sort_values(["ticker", "date"])
    groups, positions = {}, {}
    for t, g in ind.groupby("ticker"):
        g = g.reset_index(drop=True)
        g["prev_high"] = g["high"].shift(1)
        g["prev_low"] = g["low"].shift(1)
        groups[t] = g
        positions[t] = pd.Series(g.index, index=g["date"])

    rows = []
    for s in sig.itertuples(index=False):
        g = groups.get(s.ticker)
        if g is None or s.signal_date not in positions[s.ticker].index:
            continue
        pos = int(positions[s.ticker][s.signal_date])  # row number of the signal bar
        n = int(s.streak_len)
        if pos - n < 0:
            continue

        bar = g.iloc[pos]                 # the signal (touch) bar
        streak = g.iloc[pos - n:pos]      # the n gap bars right before it
        recent = streak.iloc[-recent_n:]  # the last few gap bars
        d = 1 if s.direction == "long" else -1
        atr = bar["atr14"]
        o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
        rng = h - l

        # ---- planned trade levels (all known at the signal-bar close) ----
        if d == 1:
            ext_pos = int(streak["high"].idxmax())   # bar with the streak's highest high
            extreme = streak["high"].max()
            planned_entry, stop = h + TICK, l - TICK
        else:
            ext_pos = int(streak["low"].idxmin())    # bar with the streak's lowest low
            extreme = streak["low"].min()
            planned_entry, stop = l - TICK, h + TICK
        # target_frac = 1.0 -> target is the extreme itself (Brooks's original rule)
        target = planned_entry + target_frac * (extreme - planned_entry)
        risk = (planned_entry - stop) * d       # always positive
        reward = (target - planned_entry) * d   # negative would mean target is behind entry

        # ---- 1. trend / streak strength ----
        if d == 1:
            dist = (streak["high"] - streak["ema20"]) / streak["atr14"]
        else:
            dist = (streak["ema20"] - streak["low"]) / streak["atr14"]
        ema_lag = g["ema20"].iloc[pos - slope_lag] if pos - slope_lag >= 0 else np.nan

        # ---- 2. climax (Brooks) ----
        body_dir = (recent["close"] - recent["open"]) * d  # body size in trade direction
        if d == 1:
            gaps = (streak["low"] > streak["prev_high"]).sum()   # gap up between bars
        else:
            gaps = (streak["high"] < streak["prev_low"]).sum()   # gap down between bars

        # ---- 3. signal-bar quality ----
        body_top, body_bot = max(o, c), min(o, c)
        if d == 1:
            close_pos = _safe_div(c - l, rng)         # 1 = closed at the high (strong)
            tail_with = _safe_div(body_bot - l, rng)  # lower tail = buyers stepped in
            tail_against = _safe_div(h - body_top, rng)
        else:
            close_pos = _safe_div(h - c, rng)         # 1 = closed at the low (strong for shorts)
            tail_with = _safe_div(h - body_top, rng)
            tail_against = _safe_div(body_bot - l, rng)
        prev_close = g["close"].iloc[pos - 1]

        # ---- 5. volume (average of the PREVIOUS vol_window days, excluding today) ----
        past_vol = g["volume"].iloc[max(0, pos - vol_window):pos]

        rows.append({
            "ticker": s.ticker,
            "signal_date": s.signal_date,
            "direction": s.direction,
            # identifiers / planned levels used later
            "streak_start_date": streak["date"].iloc[0],
            "extreme_date": g["date"].iloc[ext_pos],
            "_chk_entry": planned_entry, "_chk_stop": stop, "_chk_target": target,
            # 1. trend / streak
            "streak_len": n,
            "max_dist_atr": dist.max(),
            "ema_slope_atr": _safe_div((bar["ema20"] - ema_lag) * d, atr),
            "streak_return": (streak["close"].iloc[-1] / streak["open"].iloc[0] - 1) * d,
            # 2. climax
            "recent_range_atr": _safe_div((recent["high"] - recent["low"]).mean(), atr),
            "n_big_trend_bars": int((body_dir >= big_bar_atr * recent["atr14"]).sum()),
            "n_gaps_in_streak": int(gaps),
            "pullback_depth_atr": _safe_div(abs(extreme - (l if d == 1 else h)), atr),
            "bars_since_extreme": pos - ext_pos,
            # 3. signal bar
            "body_ratio": _safe_div(abs(c - o), rng),
            "close_position": close_pos,
            "tail_with": tail_with,
            "tail_against": tail_against,
            "signal_range_atr": _safe_div(rng, atr),
            "signal_with_trade": int((c - o) * d > 0),
            "signal_gap_atr": _safe_div((o - prev_close) * d, atr),
            # 4. trade geometry
            "planned_rr": _safe_div(reward, risk),
            "risk_atr": _safe_div(risk, atr),
            "reward_atr": _safe_div(reward, atr),
            # 5. volatility / volume
            "atr_pct": _safe_div(atr, c),
            "volume_ratio": _safe_div(bar["volume"], past_vol.mean()),
        })

    return pd.DataFrame(rows)


def add_market_features(features: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """
    Attach SPY / VIX context as of each signal date, plus direction-adjusted versions.
    """
    out = pd.merge_asof(
        features.sort_values("signal_date"),
        market.sort_values("date"),
        left_on="signal_date", right_on="date", direction="backward",
    ).drop(columns="date")

    d = np.where(out["direction"] == "long", 1, -1)
    # 1 if the market trend agrees with the trade direction
    out["spy_trend_with_trade"] = np.where(
        d == 1, out["spy_above_ema50"], 1 - out["spy_above_ema50"]
    )
    out["spy_ret_20d_dir"] = out["spy_ret_20d"] * d
    return out.sort_values(["ticker", "signal_date"]).reset_index(drop=True)


# Feature columns to feed the model (identifiers and _chk_ columns excluded)
FEATURE_COLS = [
    "streak_len", "max_dist_atr", "ema_slope_atr", "streak_return",
    "recent_range_atr", "n_big_trend_bars", "n_gaps_in_streak",
    "pullback_depth_atr", "bars_since_extreme",
    "body_ratio", "close_position", "tail_with", "tail_against",
    "signal_range_atr", "signal_with_trade", "signal_gap_atr",
    "planned_rr", "risk_atr", "reward_atr",
    "atr_pct", "volume_ratio",
    "spy_above_ema50", "spy_ret_20d", "vix_level",
    "spy_trend_with_trade", "spy_ret_20d_dir",
]
# Categorical features (need one-hot encoding before most models)
CATEGORICAL_COLS = ["direction", "sector"]
