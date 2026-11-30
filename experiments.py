"""
experiments.py — rule experiments on the TRAINING period (Group B2)

simulate_trades_v is the same simulation as strategy.simulate_trades, plus three rule knobs:
  entry_window : how many sessions the entry stop order stays valid (1 = original rule)
  target_frac  : target = entry + target_frac * (streak extreme - entry)  (1.0 = original)
  directions   : ("long", "short") = original; ("long",) = long-only

Rules are chosen on the training period only. The test period is never used here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from assemble import baseline_metrics

TICK = 0.01
TRAIN_END = "2024-07-01"   # same cut-off as the ML validation start


def simulate_trades_v(signals: pd.DataFrame, ind: pd.DataFrame, max_hold: int = 15,
                      entry_window: int = 1, target_frac: float = 1.0,
                      directions=("long", "short")) -> pd.DataFrame:
    """strategy.simulate_trades with adjustable rules. Same output columns as simulate_trades."""
    ind = ind.sort_values(["ticker", "date"])
    groups = {t: g.reset_index(drop=True) for t, g in ind.groupby("ticker")}
    sig = signals[(signals["event"] == "signal") & signals["direction"].isin(directions)]

    rows = []
    for s in sig.itertuples(index=False):
        g = groups[s.ticker]
        pos = g.index[g["date"] == s.signal_date][0]
        d = 1 if s.direction == "long" else -1
        streak = g.iloc[pos - s.streak_len: pos]

        # 1. planned levels; the target is moved toward the entry by target_frac
        if d == 1:
            entry, stop, extreme = s.high + TICK, s.low - TICK, streak["high"].max()
        else:
            entry, stop, extreme = s.low - TICK, s.high + TICK, streak["low"].min()
        target = entry + target_frac * (extreme - entry)

        row = {"ticker": s.ticker, "signal_date": s.signal_date, "direction": s.direction,
               "status": None, "planned_entry": entry, "stop": stop, "target": target,
               "entry_date": pd.NaT, "fill_price": np.nan, "exit_date": pd.NaT,
               "exit_price": np.nan, "exit_reason": None, "holding_days": np.nan,
               "return_pct": np.nan, "r_multiple": np.nan, "mfe_pct_of_target": np.nan}

        # 2. entry: the stop order is checked on each of the next entry_window sessions
        k, fill = None, None
        for j in range(pos + 1, pos + 1 + entry_window):
            if j >= len(g):
                break
            bar = g.iloc[j]
            if (bar["high"] >= entry) if d == 1 else (bar["low"] <= entry):
                k = j
                fill = max(entry, bar["open"]) if d == 1 else min(entry, bar["open"])
                break
        if k is None:
            # no fill: "unresolved" if the window ran past the end of the data
            row["status"] = "unresolved" if pos + entry_window >= len(g) else "unfilled"
            rows.append(row)
            continue
        entry_k = k
        row["entry_date"], row["fill_price"] = g.iloc[k]["date"], fill

        # 3. walk forward (same checks as strategy.simulate_trades)
        best = fill
        exit_price = exit_reason = None
        while True:
            bar = g.iloc[k]
            o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
            hit_stop = l <= stop if d == 1 else h >= stop
            hit_target = h >= target if d == 1 else l <= target
            if k > entry_k:
                if (o <= stop) if d == 1 else (o >= stop):
                    exit_price, exit_reason = o, "stop"
                elif (o >= target) if d == 1 else (o <= target):
                    exit_price, exit_reason = o, "target"
            if exit_price is None:
                if hit_stop and hit_target:
                    exit_price, exit_reason = stop, "same_bar"
                elif hit_stop:
                    exit_price, exit_reason = stop, "stop"
                elif hit_target:
                    exit_price, exit_reason = target, "target"
            best = max(best, h) if d == 1 else min(best, l)
            days_held = k - entry_k + 1          # entry day = 1
            if exit_price is None and days_held >= max_hold:
                exit_price, exit_reason = c, "time"
            if exit_price is not None:
                break
            k += 1
            if k >= len(g):
                break

        if exit_price is None:
            row["status"] = "unresolved"
            rows.append(row)
            continue

        # 4. outcome
        risk = (entry - stop) * d
        to_target = (target - fill) * d
        row.update({
            "status": "filled", "exit_date": g.iloc[k]["date"], "exit_price": exit_price,
            "exit_reason": exit_reason, "holding_days": k - entry_k + 1,
            "return_pct": (exit_price / fill - 1) * d,
            "r_multiple": (exit_price - fill) * d / risk,
            "mfe_pct_of_target": (best - fill) * d / to_target * 100 if to_target > 0 else np.nan,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def training_metrics(trades: pd.DataFrame, cost: float = 0.001,
                     train_end: str = TRAIN_END) -> pd.Series:
    """Baseline metrics on the training period only (signal AND exit before train_end)."""
    t = trades[trades["status"] == "filled"].copy()
    t["return_net"] = t["return_pct"] - cost
    te = pd.Timestamp(train_end)
    t = t[(t["signal_date"] < te) & (t["exit_date"] < te)]
    n_signals = (trades["signal_date"] < te).sum()
    m = baseline_metrics(t)
    m["fill_rate"] = len(t) / n_signals if n_signals else np.nan
    return m


def sweep(signals: pd.DataFrame, ind: pd.DataFrame, param: str, values,
          **fixed) -> pd.DataFrame:
    """
    Change ONE rule at a time. Example:
        sweep(signals, ind, "target_frac", [0.5, 0.75, 1.0, 1.5])
        sweep(signals, ind, "entry_window", [1, 3], target_frac=0.75)
    Returns one row of training-period metrics per value.
    """
    rows = {}
    for v in values:
        trades = simulate_trades_v(signals, ind, **{**fixed, param: v})
        rows[f"{param}={v}"] = training_metrics(trades)
        print(f"done: {param}={v}")
    return pd.DataFrame(rows).T


def by_year(signals: pd.DataFrame, ind: pd.DataFrame, cost: float = 0.001,
            train_end: str = TRAIN_END, **rules) -> pd.DataFrame:
    """Robustness check: avg R per training year for one rule set."""
    t = simulate_trades_v(signals, ind, **rules)
    t = t[t["status"] == "filled"].copy()
    t["return_net"] = t["return_pct"] - cost
    te = pd.Timestamp(train_end)
    t = t[(t["signal_date"] < te) & (t["exit_date"] < te)]
    t["year"] = t["signal_date"].dt.year
    return t.groupby(["year", "direction"]).apply(baseline_metrics, include_groups=False)[
        ["n_trades", "win_rate", "avg_r", "profit_factor"]]
