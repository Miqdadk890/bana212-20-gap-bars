"""
rule_lab.py — re-test the 20-gap-bar rules on FRESH Yahoo prices (Group B2)

Compares two exit rules on exactly the same signals and the same entry rule:

  model1 : stop 1 tick beyond the signal bar (= 1R), target = streak extreme   (frozen project rule)
  fixed  : stop 1 tick beyond the signal bar (= 1R), target = entry + k x risk  (e.g. k = 3.4)

Everything else is the frozen project setup: >= 20 gap bars, first EMA20 touch, buy/sell stop
1 cent beyond the signal bar valid for 3 sessions, same-bar stop+target counts as a stop,
time exit at the close of day 15, 0.10% round-trip cost.

Run from a terminal (needs internet access to Yahoo Finance):
    python rule_lab.py                 # all tickers in data/processed/universe.csv, target 3.4R
    python rule_lab.py --target 3.4 --tickers 100

The Streamlit app imports the same functions, so the numbers match.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
UNIVERSE_CSV = APP_DIR / "data" / "processed" / "universe.csv"

TICK = 0.01
COST = 0.001              # round trip, as a fraction of price
DOWNLOAD_START = "2009-06-01"   # extra history: 2010-2020 is a hold-out the project never used
ANALYSIS_START = "2010-01-01"
SPLITS = [                # (name, first signal date, last signal date) — project splits + extra history
    ("Pre-2021 (new hold-out)", "2010-01-01", "2020-12-31"),
    ("Train", "2021-01-01", "2024-06-30"),
    ("Validation", "2024-07-01", "2025-06-30"),
    ("Test", "2025-07-01", "2026-11-30"),
    ("Fresh (after Nov 2026)", "2026-12-01", "2100-01-01"),
]
PERIOD_ORDER = [s[0] for s in SPLITS] + ["All"]


# =====================================================================
# 1. Universe and fresh prices
# =====================================================================

def load_universe() -> pd.DataFrame:
    return pd.read_csv(UNIVERSE_CSV)


def download_prices(tickers: list[str], start: str = DOWNLOAD_START, chunk: int = 50,
                    progress=None) -> pd.DataFrame:
    """Fresh daily OHLCV from Yahoo (split/dividend adjusted), long format:
    date, ticker, open, high, low, close, volume."""
    import yfinance as yf

    frames = []
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        raw = yf.download(batch, start=start, auto_adjust=True, progress=False,
                          threads=True, group_by="ticker")
        if raw is None or raw.empty:
            continue
        for t in batch:
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            df = df.rename(columns=str.lower)
            if not {"open", "high", "low", "close", "volume"} <= set(df.columns):
                continue
            df = df[["open", "high", "low", "close", "volume"]].dropna(how="all")
            if df.empty:
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df.rename_axis("date").reset_index()
            df.insert(1, "ticker", t)
            frames.append(df)
        if progress:
            progress(min(i + chunk, len(tickers)), len(tickers))
    if not frames:
        raise RuntimeError("Yahoo Finance returned no prices.")
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


# =====================================================================
# 2. Cleaning, indicators, signals (same logic as strategy.py)
# =====================================================================

def clean_prices(df: pd.DataFrame, min_history: int = 300) -> pd.DataFrame:
    tol = 1e-6
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df.drop_duplicates(subset=["date", "ticker"], keep="first")
    df = df[df["volume"] != 0]
    px = df[["open", "high", "low", "close"]]
    bad = ((px <= 0).any(axis=1) | (df["high"] < df["low"])
           | (df[["open", "close"]].max(axis=1) > df["high"] + tol)
           | (df[["open", "close"]].min(axis=1) < df["low"] - tol))
    df = df[~bad].copy()
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df = df[df.groupby("ticker")["date"].transform("size") >= min_history]
    return df.reset_index(drop=True)


def add_indicators(df: pd.DataFrame, warmup: int = 60) -> pd.DataFrame:
    df = df.sort_values(["ticker", "date"]).copy()
    df["ema20"] = df.groupby("ticker")["close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    df["prev_close"] = df.groupby("ticker")["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["prev_close"]).abs(),
                    (df["prev_close"] - df["low"]).abs()], axis=1).max(axis=1)
    df["tr"] = tr
    df["atr14"] = df.groupby("ticker")["tr"].transform(lambda s: s.rolling(14).mean())
    df["is_warmup"] = df.groupby("ticker").cumcount() < warmup
    return df.reset_index(drop=True)


def find_signals(ind: pd.DataFrame, min_streak: int = 20, min_price: float = 5.0,
                 analysis_start: str = ANALYSIS_START) -> pd.DataFrame:
    df = ind.sort_values(["ticker", "date"]).copy()
    above = (df["low"] > df["ema20"]) & ~df["is_warmup"]
    below = (df["high"] < df["ema20"]) & ~df["is_warmup"]
    changed = (above != above.groupby(df["ticker"]).shift()) | (below != below.groupby(df["ticker"]).shift())
    segment = changed.cumsum()
    streak_above = above.groupby([df["ticker"], segment]).cumsum()
    streak_below = below.groupby([df["ticker"], segment]).cumsum()
    prev_above = streak_above.groupby(df["ticker"]).shift()
    prev_below = streak_below.groupby(df["ticker"]).shift()
    touch = (df["low"] <= df["ema20"]) & (df["ema20"] <= df["high"])
    accepted = (df["date"] >= analysis_start) & (df["close"] >= min_price)
    cols = ["ticker", "date", "open", "high", "low", "close", "ema20", "atr14"]

    out = []
    for direction, ready, prev in [("long", prev_above >= min_streak, prev_above),
                                   ("short", prev_below >= min_streak, prev_below)]:
        m = ready & touch & accepted
        part = df.loc[m, cols].copy()
        part["direction"] = direction
        part["event"] = "signal"
        part["streak_len"] = prev[m].astype(int)
        out.append(part)
    sig = pd.concat(out).rename(columns={"date": "signal_date"})
    return sig.sort_values(["ticker", "signal_date"]).reset_index(drop=True)


# =====================================================================
# 3. Trade simulation with a choice of target
# =====================================================================

def simulate(signals: pd.DataFrame, ind: pd.DataFrame, target_r: float | None = None,
             entry_window: int = 3, max_hold: int = 15) -> pd.DataFrame:
    """
    target_r=None -> the Group 2 Model 1 target (streak extreme). target_r=k -> entry + k * risk.
    Same bar-by-bar checks as experiments.simulate_trades_v; numpy arrays for speed.
    """
    ind = ind.sort_values(["ticker", "date"])
    arrays = {}
    for t, g in ind.groupby("ticker"):
        arrays[t] = (g["date"].to_numpy(), g["open"].to_numpy(float), g["high"].to_numpy(float),
                     g["low"].to_numpy(float), g["close"].to_numpy(float),
                     pd.Series(np.arange(len(g)), index=g["date"].to_numpy()))

    rows = []
    for s in signals.itertuples(index=False):
        if s.ticker not in arrays:
            continue
        dates, O, H, L, C, posmap = arrays[s.ticker]
        if s.signal_date not in posmap.index:
            continue
        pos = int(posmap[s.signal_date])
        n = len(dates)
        d = 1 if s.direction == "long" else -1
        lo_i = pos - int(s.streak_len)
        if d == 1:
            entry, stop, extreme = H[pos] + TICK, L[pos] - TICK, H[lo_i:pos].max()
        else:
            entry, stop, extreme = L[pos] - TICK, H[pos] + TICK, L[lo_i:pos].min()
        risk = (entry - stop) * d
        target = extreme if target_r is None else entry + d * target_r * risk

        row = {"ticker": s.ticker, "signal_date": s.signal_date, "direction": s.direction,
               "streak_len": int(s.streak_len), "planned_entry": entry, "stop": stop, "target": target,
               "planned_rr": (target - entry) * d / risk if risk > 0 else np.nan,
               "status": None, "entry_date": pd.NaT, "fill_price": np.nan, "exit_date": pd.NaT,
               "exit_price": np.nan, "exit_reason": None, "holding_days": np.nan,
               "return_pct": np.nan, "r_multiple": np.nan}

        k = fill = None
        for j in range(pos + 1, pos + 1 + entry_window):
            if j >= n:
                break
            if (H[j] >= entry) if d == 1 else (L[j] <= entry):
                k = j
                fill = max(entry, O[j]) if d == 1 else min(entry, O[j])
                break
        if k is None:
            row["status"] = "unresolved" if pos + entry_window >= n else "unfilled"
            rows.append(row)
            continue
        entry_k = k
        row["entry_date"], row["fill_price"] = dates[k], fill

        exit_price = exit_reason = None
        while True:
            o, h, l, c = O[k], H[k], L[k], C[k]
            hit_stop = (l <= stop) if d == 1 else (h >= stop)
            hit_target = (h >= target) if d == 1 else (l <= target)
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
            if exit_price is None and (k - entry_k + 1) >= max_hold:
                exit_price, exit_reason = c, "time"
            if exit_price is not None:
                break
            k += 1
            if k >= n:
                break

        if exit_price is None:
            row["status"] = "open"           # still running on the latest bar
            rows.append(row)
            continue
        row.update({"status": "filled", "exit_date": dates[k], "exit_price": exit_price,
                    "exit_reason": exit_reason, "holding_days": k - entry_k + 1,
                    "return_pct": (exit_price / fill - 1) * d,
                    "r_multiple": (exit_price - fill) * d / risk})
        rows.append(row)

    out = pd.DataFrame(rows)
    filled = out["status"] == "filled"
    # cost expressed in R: 0.10% of the fill price divided by the risk per share
    out["cost_r"] = COST * out["fill_price"] / (out["planned_entry"] - out["stop"]).abs()
    out["r_net"] = out["r_multiple"] - out["cost_r"]
    out.loc[~filled, ["r_net"]] = np.nan
    out["period"] = assign_period(out)
    return out


def assign_period(trades: pd.DataFrame) -> pd.Series:
    """Period by signal date; trades whose exit falls in a later period are dropped
    (period = None), as in the project."""
    period = pd.Series(None, index=trades.index, dtype=object)
    for name, a, b in SPLITS:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        in_sig = (trades["signal_date"] >= a) & (trades["signal_date"] <= b)
        exit_ok = trades["exit_date"].isna() | (trades["exit_date"] <= b)
        period[in_sig & exit_ok] = name
    return period


# =====================================================================
# 4. Results
# =====================================================================

def summarize(trades: pd.DataFrame) -> pd.DataFrame:
    """One row per period: trades, win rate, break-even win rate, avg R before / after costs."""
    t = trades[(trades["status"] == "filled") & trades["period"].notna()]
    rows = []
    for name in PERIOD_ORDER:
        g = t if name == "All" else t[t["period"] == name]
        if g.empty:
            continue
        wins = g["r_net"] > 0
        avg_win = g.loc[wins, "r_net"].mean() if wins.any() else np.nan
        avg_loss = -g.loc[~wins, "r_net"].mean() if (~wins).any() else np.nan
        rows.append({
            "Period": name,
            "Trades": len(g),
            "Winners": int(wins.sum()),
            "Losers": int((~wins).sum()),
            "Win rate": wins.mean(),
            "Break-even win rate": avg_loss / (avg_win + avg_loss) if avg_win and avg_loss else np.nan,
            "Target hit": (g["exit_reason"] == "target").mean(),
            "Avg R (before costs)": g["r_multiple"].mean(),
            "Avg R (after costs)": g["r_net"].mean(),
            "Total R (after costs)": g["r_net"].sum(),
        })
    return pd.DataFrame(rows)


def compare_rules(signals, ind, target_r: float = 3.4, **kw) -> tuple[pd.DataFrame, dict]:
    """Side-by-side table for the Group 2 Model 1 rule vs the fixed-R target."""
    runs = {"Group 2 Model 1 rule: target = streak extreme": simulate(signals, ind, None, **kw),
            f"Fixed: 1R stop, {target_r:g}R target": simulate(signals, ind, target_r, **kw)}
    tables = []
    for name, tr in runs.items():
        s = summarize(tr)
        s.insert(0, "Rule", name)
        tables.append(s)
    return pd.concat(tables, ignore_index=True), runs


def target_sweep(signals, ind, targets=(1.0, 1.5, 2.0, 2.5, 3.0, 3.4, 4.0, 5.0), period="Train", **kw):
    """Win rate and avg R for each fixed target, on one period (Train by default, so the
    choice of target is not made on the test period)."""
    rows = []
    for k in targets:
        s = summarize(simulate(signals, ind, k, **kw)).set_index("Period")
        if period in s.index:
            r = s.loc[period]
            rows.append({"Target (R)": k, "Trades": int(r["Trades"]), "Win rate": r["Win rate"],
                         "Break-even win rate": r["Break-even win rate"],
                         "Target hit": r["Target hit"],
                         "Avg R (after costs)": r["Avg R (after costs)"]})
    return pd.DataFrame(rows)


def latest_signals(signals: pd.DataFrame, ind: pd.DataFrame, target_r: float = 3.4,
                   n_sessions: int = 5) -> pd.DataFrame:
    """Signals from the last n_sessions trading days, with the planned orders under both rules.
    Paper trading only — not advice."""
    last_dates = np.sort(ind["date"].unique())[-n_sessions:]
    recent = signals[signals["signal_date"].isin(last_dates)].copy()
    if recent.empty:
        return recent
    d = np.where(recent["direction"] == "long", 1, -1)
    recent["entry_order"] = np.where(d == 1, recent["high"] + TICK, recent["low"] - TICK)
    recent["stop_1R"] = np.where(d == 1, recent["low"] - TICK, recent["high"] + TICK)
    risk = (recent["entry_order"] - recent["stop_1R"]).abs()
    recent[f"target_{target_r:g}R"] = recent["entry_order"] + d * target_r * risk
    recent["risk_pct"] = risk / recent["entry_order"]
    return recent[["signal_date", "ticker", "direction", "streak_len", "entry_order", "stop_1R",
                   f"target_{target_r:g}R", "risk_pct"]].sort_values("signal_date", ascending=False)


def score_with_frozen_model(signals: pd.DataFrame, ind: pd.DataFrame, spy: pd.DataFrame,
                            vix: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame | None:
    """Score signals with the frozen classifier (model_a.joblib) if features.py and the model
    are available. p was trained on the Group 2 Model 1 target, so it is a win probability for THAT rule."""
    try:
        import joblib
        from features import (CATEGORICAL_COLS, FEATURE_COLS, add_market_features,
                              build_market_features, compute_signal_features)
        model = joblib.load(APP_DIR / "model_a.joblib")
    except Exception:
        return None
    feats = compute_signal_features(signals, ind)
    feats = add_market_features(feats, build_market_features(spy, vix))
    feats = feats.merge(universe[["ticker", "sector"]], on="ticker", how="left")
    feats["p_win_model1"] = model.predict_proba(feats[FEATURE_COLS + CATEGORICAL_COLS])[:, 1]
    feats["ev_model1"] = feats["p_win_model1"] * feats["planned_rr"] - (1 - feats["p_win_model1"])
    return feats[["ticker", "signal_date", "direction", "p_win_model1", "ev_model1"]]


def build_dataset(n_tickers: int | None = None, progress=None, start: str = DOWNLOAD_START):
    """Download fresh prices and return (ind, signals, spy, vix, universe)."""
    universe = load_universe()
    tickers = universe["ticker"].tolist()[:n_tickers] if n_tickers else universe["ticker"].tolist()
    prices = download_prices(tickers + ["SPY", "^VIX"], start=start, progress=progress)
    spy = prices[prices["ticker"] == "SPY"]
    vix = prices[prices["ticker"] == "^VIX"]
    stocks = prices[~prices["ticker"].isin(["SPY", "^VIX"])]
    ind = add_indicators(clean_prices(stocks))
    return ind, find_signals(ind), spy, vix, universe


# =====================================================================
# Command line
# =====================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=float, default=3.4, help="fixed target in R (default 3.4)")
    ap.add_argument("--tickers", type=int, default=None, help="use only the first N tickers")
    args = ap.parse_args()

    pd.set_option("display.width", 200, "display.max_columns", 20)
    ind, signals, spy, vix, universe = build_dataset(
        args.tickers, progress=lambda i, n: print(f"downloaded {i}/{n}"))
    print(f"\nPrices up to {ind['date'].max().date()} · {ind['ticker'].nunique()} tickers · "
          f"{len(signals)} signals\n")
    table, runs = compare_rules(signals, ind, args.target)
    print(table.round(3).to_string(index=False))
    print("\nTarget sweep on the TRAIN period:")
    print(target_sweep(signals, ind).round(3).to_string(index=False))
    print("\nLatest signals (paper only):")
    print(latest_signals(signals, ind, args.target).round(2).to_string(index=False))
    table.to_csv(APP_DIR / "rule_lab_results.csv", index=False)
