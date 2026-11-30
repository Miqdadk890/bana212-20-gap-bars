"""
strategy.py — all functions for the 20-gap-bar strategy (Group B2)

Part 1: stock universe + data download + data loading

"""

from __future__ import annotations

import time
from io import StringIO
from pathlib import Path


import pandas as pd
import numpy as np
import requests
import yfinance as yf

# =====================================================================
# Paths and constants
# =====================================================================

# __file__ is this file's own path; .parent is its folder (the project root)
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"              # raw downloads, never edited
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"  # cleaned / derived data

# Download from mid-2020 so EMA / ATR have a "warm-up" period;
# the actual analysis starts in 2021.
DOWNLOAD_START = "2020-06-01"
ANALYSIS_START = "2021-01-01"

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
# Wikipedia rejects requests without a User-Agent, so we identify ourselves
HEADERS = {"User-Agent": "Mozilla/5.0 (BANA 212 student project)"}

TICK=0.01

def ensure_dirs() -> None:
    """Create data/raw and data/processed (does nothing if they exist)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================================
# Stock universe
# =====================================================================

def get_sp500_universe(member_since: str = ANALYSIS_START) -> pd.DataFrame:
    """
    Read the current S&P 500 constituents from Wikipedia and keep only
    companies that joined the index BEFORE `member_since`.
    (This removes the survivorship bias from companies added later.)

    Returns columns: ticker, name, sector, date_added, cap_bucket
    """
    # 1) Fetch the page. pd.read_html turns every <table> into a DataFrame.
    html = requests.get(SP500_URL, headers=HEADERS, timeout=30).text
    tables = pd.read_html(StringIO(html))
    df = tables[0]  # the first table is the constituents list

    # 2) Standardize column names (lowercase, underscores), keep what we need
    df = df.rename(columns={
        "Symbol": "ticker",
        "Security": "name",
        "GICS Sector": "sector",
        "Date added": "date_added",
    })
    df = df[["ticker", "name", "sector", "date_added"]].copy()

    # 3) Yahoo ticker format: BRK.B -> BRK-B
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)

    # 4) Convert to dates; anything unparseable becomes NaT (missing)
    df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")

    n_all = len(df)
    n_unknown = df["date_added"].isna().sum()

    # 5) Keep only companies added before member_since
    df = df[df["date_added"] < pd.Timestamp(member_since)].copy()

    # 6) Cap bucket: all S&P 500 names are large caps
    df["cap_bucket"] = "large"

    print(f"Current S&P 500 constituents: {n_all}")
    print(f"  Unparseable date_added: {n_unknown} (excluded)")
    print(f"  In the index before {member_since}: {len(df)} (kept)")
    return df.reset_index(drop=True)


# =====================================================================
# Download and cache daily prices
# =====================================================================

def _file_name(ticker: str) -> str:
    """Turn a ticker into a safe file name, e.g. ^VIX -> _VIX.parquet"""
    return ticker.replace("^", "_") + ".parquet"


def download_one(ticker: str, start: str = DOWNLOAD_START,
                 force: bool = False) -> str:
    """
    Download daily OHLCV (adjusted) for one ticker and save it as
    data/raw/<ticker>.parquet.

    Returns a status string:
      "skipped"  file already exists (lets you resume an interrupted run)
      "ok"       downloaded successfully
      "empty"    Yahoo returned no data
    """
    path = RAW_DIR / _file_name(ticker)
    if path.exists() and not force:
        return "skipped"

    # auto_adjust=True: prices adjusted for splits and dividends
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)

    if df is None or df.empty:
        return "empty"

    # Newer yfinance versions may return two-level column names even for a
    # single ticker (e.g. ("Close", "AAPL")). Flatten them to one level.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Lowercase column names, keep the five OHLCV columns
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index = pd.to_datetime(df.index).tz_localize(None)  # drop time zone info
    df.index.name = "date"
    df.columns.name = None

    df.to_parquet(path)
    return "ok"


def download_many(tickers: list[str], pause: float = 0.5,
                  force: bool = False) -> pd.DataFrame:
    """
    Download many tickers. If one fails, record the error and move on
    instead of crashing the whole loop.
    Returns a log table: ticker, status, error
    """
    ensure_dirs()
    log = []
    for i, t in enumerate(tickers, start=1):
        try:
            status = download_one(t, force=force)
            log.append({"ticker": t, "status": status, "error": None})
            if status == "ok":
                time.sleep(pause)  # pause only after real downloads (avoid rate limits)
        except Exception as e:  # record any error and continue
            log.append({"ticker": t, "status": "error", "error": str(e)})

        if i % 25 == 0 or i == len(tickers):
            print(f"Progress: {i}/{len(tickers)}")

    log = pd.DataFrame(log)
    print(log["status"].value_counts().to_string())
    return log


def load_prices(tickers: list[str] | None = None) -> pd.DataFrame:
    """
    Read files from data/raw and combine them into one "long" table:
    each row = one ticker on one day;
    columns = date, ticker, open, high, low, close, volume

    tickers=None reads every file in data/raw.
    """
    if tickers is None:
        paths = sorted(RAW_DIR.glob("*.parquet"))
        pairs = [(p.stem.replace("_", "^", 1) if p.stem.startswith("_") else p.stem, p)
                 for p in paths]
    else:
        pairs = [(t, RAW_DIR / _file_name(t)) for t in tickers]

    frames = []
    for t, p in pairs:
        if not p.exists():
            print(f"No file found for {t}, skipping")
            continue
        df = pd.read_parquet(p).reset_index()  # move date from the index to a column
        df.insert(1, "ticker", t)              # insert ticker as the 2nd column
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No data files found in {RAW_DIR}. Run download_many() first.")

    prices = pd.concat(frames, ignore_index=True)
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    return prices

# =====================================================================
# Clean prices
# =====================================================================

def clean_prices(prices: pd.DataFrame, min_history: int=300):

    """ clean the long price table.
    returns: clean - the cleaned dataframe
    report: one row per cleaning step, rows_before, rows_after, removed"""

    report=[]
    df= prices.copy()
    tol = 1e-6   # 0.000001, far larger than float error, far smaller than one cent

    # Missing values
    before=len(df)
    df= df.dropna(subset=["open","high","low","close"])
    report.append({"step": "remove missing values", "rows_before": before,
               "rows_after": len(df), "removed": before - len(df)})
    # Duplicate rows
    before=len(df)
    df= df.drop_duplicates(subset=["date","ticker"], keep="first")

    report.append({"step": "remove duplicate lines", "rows_before": before,
                   "rows_after": len(df), "removed": before - len(df)})
    # Zero volume
    before=len(df)
    df = df[df["volume"]!=0]
    report.append({"step": "remove days with 0 volume", "rows_before": before,
                       "rows_after": len(df), "removed": before - len(df)})

    # Abnormal values (open/close outside the high-low range)
    before=len(df)
    nonpositive      = (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    high_below_low   = df["high"]<df["low"]
    open_close_above = df[["open","close"]].max(axis=1) > (df["high"] + tol) # max of open/close above high
    open_close_below = df[["open","close"]].min(axis=1) < (df["low"] - tol)     # min of open/close below low
    df=df[~(nonpositive|high_below_low|open_close_above|open_close_below)]
    report.append({"step": "remove days with abnormal values", "rows_before": before,
                   "rows_after": len(df), "removed": before - len(df)})
    # Fix float-rounding rows
    before=len(df)
    newhigh=df[["open","high","low","close"]].max(axis=1)
    newlow=df[["open","high","low","close"]].min(axis=1)
    high_changed= newhigh != df["high"]
    low_changed= newlow !=df["low"]
    changed = high_changed | low_changed
    n_fixed=changed.sum()
    df["high"]=newhigh
    df["low"]=newlow
    report.append({"step": "fix values with rounding issues", "rows_before": before,
                       "rows_after": len(df), "fixed": n_fixed})

    # Tickers with no history
    before=len(df)
    little_history=df.groupby("ticker")["date"].transform("size")<min_history
    df=df[~little_history]
    report.append({"step": "remove if ticker has less than minimum history", "rows_before": before,
                       "rows_after": len(df), "removed": before - len(df)})

    return df.reset_index(drop=True), pd.DataFrame(report)

# =====================================================================
# Indicators: EMA20 and ATR14
# =====================================================================

def add_indicators(df:pd.DataFrame,ema_span: int=20,
                   atr_window:int=14,warmup:int=60)->pd.DataFrame:
    """
    Add indicator columns to the cleaned long price table:
    ema20, prev_close, tr, atr14, is_warmup
    """
    df=df.sort_values(["ticker","date"]).copy()

    # EMA20
    df["ema20"]=df.groupby("ticker")["close"].transform(lambda s: s.ewm(span=ema_span,adjust=False).mean())

    # Previous close
    df["prev_close"]=df.groupby("ticker")["close"].shift(1)

    # True range, so gap-ups and gap-downs are included
    tr_1=df["high"]-df["low"]
    tr_2=(df["high"]-df["prev_close"]).abs()
    tr_3=(df["prev_close"]-df["low"]).abs()

    df["tr"]=pd.concat([tr_1,tr_2,tr_3],axis=1).max(axis=1)

    # ATR over 14 days
    df["atr14"]=df.groupby("ticker")["tr"].transform(lambda s: s.rolling(atr_window).mean())

    # Flag the warm-up period
    df["is_warmup"]=df.groupby("ticker").cumcount()<warmup

    return df

# =====================================================================
# Signal identification
# =====================================================================
def find_signals(ind: pd.DataFrame, min_streak: int = 20,
                 min_price: float = 5.0) -> pd.DataFrame:
    """
    Find first-touch signals and gap-through events after >= min_streak gap bars.
    Returns one row per event.
    """
    df = ind.sort_values(["ticker", "date"]).copy()

    # Outside the warm-up, is each bar entirely above / below the EMA?
    above = (df["low"]>df["ema20"]) & ~df["is_warmup"]
    below = (df["high"]<df["ema20"]) & ~df["is_warmup"]

    # Did the side (above / below) change since yesterday?
    changed= (above!=above.groupby(df["ticker"]).shift())|(below!=below.groupby(df["ticker"]).shift())

    # A change of side starts a new segment (cumulative sum of changes)
    segment= changed.cumsum()

    # Length of each above / below segment
    streak_above=above.groupby([df["ticker"],segment]).cumsum()
    streak_below=below.groupby([df["ticker"],segment]).cumsum()

    # Length of the streak up to yesterday
    prev_streak_above=streak_above.groupby(df["ticker"]).shift()
    prev_streak_below=streak_below.groupby(df["ticker"]).shift()

    # Signal condition 1: today's range contains the EMA (the touch)
    touch = (df["low"] <= df["ema20"]) & (df["ema20"] <= df["high"])

    # Signal condition 2: a long enough streak before the touch
    long_ready  = prev_streak_above >= min_streak
    short_ready = prev_streak_below >= min_streak

    long_signal  = long_ready  & touch
    long_gap     = long_ready  & (df["high"] < df["ema20"])   # jumped entirely below
    short_signal = short_ready & touch
    short_gap    = short_ready & (df["low"] > df["ema20"])    # jumped entirely above

    # Filter: minimum price
    accepted = (df["date"] >= "2021-01-01") & (df["close"] >= min_price)

    # Build the signal table
    cols = ["ticker", "date", "open", "high", "low", "close", "ema20", "atr14"]

    is_long = (long_signal | long_gap) & accepted
    longs = df.loc[is_long, cols].copy()
    longs["direction"] = "long"
    longs["event"] = np.where(long_signal[is_long], "signal", "gap_through")
    longs["streak_len"] = prev_streak_above[is_long].astype(int)

    is_short = (short_signal | short_gap) & accepted
    shorts = df.loc[is_short, cols].copy()
    shorts["direction"] = "short"
    shorts["event"] = np.where(short_signal[is_short], "signal", "gap_through")
    shorts["streak_len"] = prev_streak_below[is_short].astype(int)

    signals = pd.concat([longs, shorts]).rename(columns={"date": "signal_date"})
    signals = signals[["ticker", "signal_date", "direction", "event", "streak_len",
                    "open", "high", "low", "close", "ema20", "atr14"]]
    return signals.sort_values(["ticker", "signal_date"]).reset_index(drop=True)

# =====================================================================
# Trade simulation
# =====================================================================

def simulate_trades(signals: pd.DataFrame, ind: pd.DataFrame,
                    max_hold: int = 15) -> pd.DataFrame:
    """
    Simulate one trade per signal (gap-throughs are skipped).
    max_hold: time exit at the close of bar number max_hold (entry day = bar 1)
    """
    ind = ind.sort_values(["ticker", "date"])
    # one small table per ticker, rows numbered 0, 1, 2, ...
    groups = {t: g.reset_index(drop=True) for t, g in ind.groupby("ticker")}

    rows = []
    for s in signals[signals["event"] == "signal"].itertuples(index=False):
        g = groups[s.ticker]
        pos = g.index[g["date"] == s.signal_date][0] # row number of the signal bar
        d = 1 if s.direction == "long" else -1
        streak = g.iloc[pos - s.streak_len: pos]  # the gap bars before the signal

        # ---------- 1. planned levels ----------
        if d == 1:
            entry, stop, target = s.high + TICK, s.low - TICK, streak["high"].max()
        else:
            entry, stop, target = s.low - TICK, s.high + TICK, streak["low"].min()

        row = {"ticker": s.ticker, "signal_date": s.signal_date, "direction": s.direction,
               "status": None, "planned_entry": entry, "stop": stop, "target": target,
               "entry_date": pd.NaT, "fill_price": np.nan, "exit_date": pd.NaT,
               "exit_price": np.nan, "exit_reason": None, "holding_days": np.nan,
               "return_pct": np.nan, "r_multiple": np.nan, "mfe_pct_of_target": np.nan}

        # ---------- 2. entry day ----------
        k = pos + 1
        if k >= len(g):    # signal on the last day of data: nothing after it yet
            row["status"] = "unresolved"; rows.append(row); continue
        bar = g.iloc[k]
        filled = bar["high"] >= entry if d == 1 else bar["low"] <= entry
        if not filled:
            row["status"] = "unfilled"; rows.append(row); continue
        fill = max(bar["open"],entry) if d== 1 else min(entry,bar["open"])
        row["entry_date"], row["fill_price"] = bar["date"], fill

        # ---------- 3. walk forward day by day ----------
        best = fill                                    # best price reached, for MFE
        exit_price = exit_reason = None
        while True:
            bar = g.iloc[k]
            o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
            hit_stop = l <= stop if d == 1 else h >= stop
            hit_target = h >= target if d == 1 else l <= target

            # (a) gap at the open -- not on the entry day
            if k > pos + 1:
                if (o <= stop) if d == 1 else (o >= stop):
                    exit_price, exit_reason = o, "stop"
                elif (o >= target) if d == 1 else (o <= target):
                    exit_price, exit_reason = o, "target"

            # (b) during the day
            if exit_price is None:
                if hit_stop and hit_target:
                    exit_price, exit_reason = stop, "same_bar"   # assume stop first
                elif hit_stop:
                    exit_price, exit_reason = stop, "stop"
                elif hit_target:
                    exit_price, exit_reason = target, "target"

            best = max(best, h) if d == 1 else min(best, l)

            # (c) time exit
            days_held = k - pos                        # entry day = 1
            if exit_price is None and days_held >=max_hold:
                exit_price, exit_reason = c, "time"

            if exit_price is not None:                  # exit found today: stop walking
                break
            k += 1
            if k >= len(g):                            # ran out of data
                break

        if exit_price is None:
            row["status"] = "unresolved"; rows.append(row); continue

        # ---------- 4. record the outcome ----------
        risk = (entry - stop) * d
        to_target = (target - fill) * d
        row.update({
            "status": "filled",
            "exit_date": g.iloc[k]["date"], "exit_price": exit_price,
            "exit_reason": exit_reason, "holding_days": k - pos,
            "return_pct": (exit_price - fill)/fill * d,
            "r_multiple": (exit_price - fill) * d / risk,
            "mfe_pct_of_target": (best - fill) * d / to_target * 100 if to_target > 0 else np.nan,
        })
        rows.append(row)
    return pd.DataFrame(rows)



