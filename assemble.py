"""
assemble.py — build the final dataset, data dictionary, and
descriptive statistics (Group B2)

Expected inputs
---------------
signals  : strategy.find_signals()      -> one row per event (signal or gap_through)
trades   : strategy.simulate_trades()   -> one row per real signal, columns:
             ticker, signal_date, direction, status,
             planned_entry, stop, target,
             entry_date, fill_price, exit_date, exit_price, exit_reason,
             holding_days, return_pct, r_multiple, mfe_pct_of_target
           status      : "filled" / "unfilled" / "unresolved"
           exit_reason : "target" / "stop" / "time" / "same_bar"
features : features.compute_signal_features() + add_market_features()
universe : data/processed/universe.csv (ticker, sector, cap_bucket, ...)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEYS = ["ticker", "signal_date", "direction"]

TRADE_COLS = [
    "ticker", "signal_date", "direction", "status",
    "planned_entry", "stop", "target",
    "entry_date", "fill_price", "exit_date", "exit_price", "exit_reason",
    "holding_days", "return_pct", "r_multiple", "mfe_pct_of_target",
]


# =====================================================================
# Assemble the final dataset
# =====================================================================

def check_trades(trades: pd.DataFrame) -> None:
    """Fail early with a clear message if the trade table is missing columns."""
    missing = [c for c in TRADE_COLS if c not in trades.columns]
    if missing:
        raise ValueError(f"trades is missing columns: {missing}")


def assemble_dataset(signals: pd.DataFrame, trades: pd.DataFrame,
                     features: pd.DataFrame, universe: pd.DataFrame,
                     cost: float = 0.001) -> pd.DataFrame:
    """
    One row per setup (signals AND gap-throughs), with outcomes, label and features.

    cost : assumed round-trip trading cost as a fraction (0.001 = 0.1%),
           subtracted from return_pct before labelling.
    """
    check_trades(trades)

    # Start from every event so gap-throughs stay visible in the funnel
    df = signals[KEYS + ["event"]].merge(trades[TRADE_COLS], on=KEYS, how="left")
    df.loc[df["event"] == "gap_through", "status"] = "gap_through"

    # Features exist only for real signals
    df = df.merge(features, on=KEYS, how="left")

    # Cross-check: planned levels from simulate_trades vs. features.py
    # (two independent implementations should agree)
    chk = df["status"].isin(["filled", "unfilled", "unresolved"])
    for a, b in [("planned_entry", "_chk_entry"), ("stop", "_chk_stop"), ("target", "_chk_target")]:
        n_bad = (chk & ((df[a] - df[b]).abs() > 1e-6)).sum()
        if n_bad:
            print(f"WARNING: {n_bad} rows where {a} differs between trades and features")
    df = df.drop(columns=[c for c in df.columns if c.startswith("_chk_")])

    # Sector / cap bucket (SPY etc. are not in the universe -> NaN, which is fine)
    df = df.merge(universe[["ticker", "sector", "cap_bucket"]], on="ticker", how="left")

    # Outcome after costs and the ML label (only for trades that have an outcome)
    has_outcome = df["status"] == "filled"
    df["return_net"] = np.where(has_outcome, df["return_pct"] - cost, np.nan)
    df["label"] = np.where(has_outcome, (df["return_net"] > 0).astype(float), np.nan)

    return df.sort_values(["signal_date", "ticker"]).reset_index(drop=True)


# =====================================================================
# Data dictionary
# =====================================================================

DATA_DICTIONARY = [
    # (column, group, meaning, known when)
    ("ticker", "id", "Stock ticker (Yahoo format)", "-"),
    ("signal_date", "id", "Date of the signal (touch) bar", "signal close"),
    ("direction", "id", "long or short", "signal close"),
    ("event", "id", "signal or gap_through", "signal close"),
    ("sector", "id", "GICS sector", "-"),
    ("cap_bucket", "id", "large (S&P 500) / mid (S&P 400)", "-"),
    ("streak_start_date", "id", "First gap bar of the streak", "signal close"),
    ("extreme_date", "id", "Bar with the streak's extreme (target)", "signal close"),
    ("planned_entry", "level", "Signal high + $0.01 (long) / low - $0.01 (short)", "signal close"),
    ("stop", "level", "Signal low - $0.01 (long) / high + $0.01 (short)", "signal close"),
    ("target", "level", "Streak's highest high (long) / lowest low (short)", "signal close"),
    ("status", "outcome", "filled / unfilled / unresolved / gap_through", "after entry day"),
    ("entry_date", "outcome", "Day the entry order filled", "entry day"),
    ("fill_price", "outcome", "Actual fill: worse of stop price and open", "entry day"),
    ("exit_date", "outcome", "Day the trade closed", "exit"),
    ("exit_price", "outcome", "Actual exit price", "exit"),
    ("exit_reason", "outcome", "target / stop / time / same_bar", "exit"),
    ("holding_days", "outcome", "Trading days from entry to exit", "exit"),
    ("return_pct", "outcome", "Gross return of the trade (direction-adjusted)", "exit"),
    ("return_net", "outcome", "return_pct minus round-trip cost", "exit"),
    ("r_multiple", "outcome", "Profit or loss divided by risk per share", "exit"),
    ("mfe_pct_of_target", "outcome", "Max favourable move as % of distance to target", "exit"),
    ("label", "outcome", "1 if return_net > 0, else 0 (ML target)", "exit"),
    ("streak_len", "feature", "Number of consecutive gap bars", "signal close"),
    ("max_dist_atr", "feature", "Furthest the streak got from the EMA, in ATRs", "signal close"),
    ("ema_slope_atr", "feature", "EMA change over 5 days in ATRs (direction-adjusted)", "signal close"),
    ("streak_return", "feature", "Return over the streak (direction-adjusted)", "signal close"),
    ("recent_range_atr", "feature", "Average range of the last 5 gap bars, in ATRs", "signal close"),
    ("n_big_trend_bars", "feature", "Last 5 gap bars with body >= 0.6 ATR in trend direction", "signal close"),
    ("n_gaps_in_streak", "feature", "Price gaps between bars during the streak", "signal close"),
    ("pullback_depth_atr", "feature", "Extreme to signal-bar low (long) / high (short), in ATRs", "signal close"),
    ("bars_since_extreme", "feature", "Bars between the extreme and the signal bar", "signal close"),
    ("body_ratio", "feature", "Signal bar body / range", "signal close"),
    ("close_position", "feature", "Where the signal bar closed in its range (1 = best for trade)", "signal close"),
    ("tail_with", "feature", "Tail in favour of the trade / range", "signal close"),
    ("tail_against", "feature", "Tail against the trade / range", "signal close"),
    ("signal_range_atr", "feature", "Signal bar range in ATRs", "signal close"),
    ("signal_with_trade", "feature", "1 if the signal bar closed in the trade direction", "signal close"),
    ("signal_gap_atr", "feature", "Signal bar open vs previous close, in ATRs (direction-adjusted)", "signal close"),
    ("planned_rr", "feature", "Planned reward / risk from planned levels", "signal close"),
    ("risk_atr", "feature", "Planned risk in ATRs", "signal close"),
    ("reward_atr", "feature", "Planned reward in ATRs", "signal close"),
    ("atr_pct", "feature", "ATR14 / close (volatility in %)", "signal close"),
    ("volume_ratio", "feature", "Signal-day volume / average of previous 20 days", "signal close"),
    ("spy_above_ema50", "feature", "1 if SPY closed above its 50-day EMA", "signal close"),
    ("spy_ret_20d", "feature", "SPY return over the last 20 trading days", "signal close"),
    ("vix_level", "feature", "VIX close", "signal close"),
    ("spy_trend_with_trade", "feature", "1 if the SPY trend agrees with the trade direction", "signal close"),
    ("spy_ret_20d_dir", "feature", "spy_ret_20d, direction-adjusted", "signal close"),
]


def write_data_dictionary(path) -> pd.DataFrame:
    """Save the data dictionary as a Markdown table and return it as a DataFrame."""
    dd = pd.DataFrame(DATA_DICTIONARY, columns=["column", "group", "meaning", "known_when"])
    lines = ["# Data dictionary — trades dataset", "",
             "Prices are split- and dividend-adjusted (Yahoo, auto_adjust=True). "
             "EMA20 uses adjust=False; ATR14 is a 14-day simple average of true range.",
             "Columns in the 'outcome' group must NEVER be used as features.", "",
             "| column | group | meaning | known when |", "|---|---|---|---|"]
    lines += [f"| `{r.column}` | {r.group} | {r.meaning} | {r.known_when} |"
              for r in dd.itertuples()]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return dd


# =====================================================================
# Descriptive statistics
# =====================================================================

def funnel(n_universe: int, prices: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    """Data funnel: universe -> tickers with data -> setups -> filled trades."""
    st = dataset["status"].value_counts()
    steps = [
        ("Tickers in universe", n_universe),
        ("Tickers with clean price data", prices["ticker"].nunique()),
        ("Tickers with at least one setup", dataset["ticker"].nunique()),
        ("Setups (signals + gap-throughs)", len(dataset)),
        ("  dropped: gap-through", int(st.get("gap_through", 0))),
        ("  entry order not filled", int(st.get("unfilled", 0))),
        ("  unresolved at data end", int(st.get("unresolved", 0))),
        ("Filled trades with an outcome", int(st.get("filled", 0))),
    ]
    return pd.DataFrame(steps, columns=["step", "count"])


def baseline_metrics(trades: pd.DataFrame) -> pd.Series:
    """
    Performance of a set of filled trades (no ML: every signal taken).

    avg_r          : average R per trade = expectancy (the key number)
    profit_factor  : total profit / total loss (> 1 means profitable)
    max_drawdown_r : worst peak-to-trough drop of cumulative R,
                     with trades ordered by exit date (1R risked per trade)
    """
    t = trades[trades["status"] == "filled"].sort_values("exit_date")
    r = t["r_multiple"]
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    equity = r.cumsum()
    return pd.Series({
        "n_trades": len(t),
        "win_rate": (t["return_net"] > 0).mean(),
        "avg_r": r.mean(),
        "median_r": r.median(),
        "avg_return_net": t["return_net"].mean(),
        "profit_factor": wins / losses if losses > 0 else np.nan,
        "max_drawdown_r": (equity.cummax() - equity).max(),
        "avg_holding_days": t["holding_days"].mean(),
    })


def metrics_by(trades: pd.DataFrame, by) -> pd.DataFrame:
    """baseline_metrics for each group, e.g. by='direction' or by=year."""
    return trades.groupby(by).apply(baseline_metrics, include_groups=False)


def plot_exit_reasons(trades: pd.DataFrame, ax=None):
    t = trades[trades["status"] == "filled"]
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    t["exit_reason"].value_counts().plot.bar(ax=ax, color="#378ADD")
    ax.set_title("Exit reasons")
    ax.set_ylabel("Trades")
    return ax


def plot_holding_days(trades: pd.DataFrame, ax=None):
    """Histogram of holding days + the 95th percentile (used to choose N)."""
    t = trades[trades["status"] == "filled"]
    ax = ax or plt.subplots(figsize=(7, 3.5))[1]
    ax.hist(t["holding_days"], bins=40, color="#378ADD")
    p95 = t["holding_days"].quantile(0.95)
    ax.axvline(p95, color="#D85A30", linestyle="--", label=f"95th percentile = {p95:.0f} days")
    ax.set_title("Holding days")
    ax.set_xlabel("Trading days")
    ax.legend()
    return ax


def plot_mfe(trades: pd.DataFrame, ax=None):
    """How far trades got toward the target before exiting (100% = target reached)."""
    t = trades[trades["status"] == "filled"]
    ax = ax or plt.subplots(figsize=(7, 3.5))[1]
    ax.hist(t["mfe_pct_of_target"].clip(upper=150), bins=30, color="#1D9E75")
    ax.axvline(100, color="#D85A30", linestyle="--", label="Target")
    ax.set_title("Maximum favourable excursion (% of distance to target)")
    ax.set_xlabel("% of distance to target (capped at 150)")
    ax.legend()
    return ax


def plot_equity_curve(trades: pd.DataFrame, ax=None, label="All signals"):
    """Cumulative R over time, risking 1R on every trade."""
    t = trades[trades["status"] == "filled"].sort_values("exit_date")
    ax = ax or plt.subplots(figsize=(8, 3.5))[1]
    ax.plot(t["exit_date"], t["r_multiple"].cumsum(), label=label)
    ax.axhline(0, color="#888780", linewidth=0.8)
    ax.set_title("Equity curve (cumulative R)")
    ax.set_ylabel("Cumulative R")
    ax.legend()
    return ax
