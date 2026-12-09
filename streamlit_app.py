import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data" / "processed"

HEADLINE = pd.DataFrame(
    [
        {"Period": "Train", "Take every signal": "-0.12R", "ML filter (EV, top half)": "—"},
        {"Period": "Validation", "Take every signal": "+0.12R", "ML filter (EV, top half)": "+0.25R"},
        {"Period": "Test", "Take every signal": "-0.17R", "ML filter (EV, top half)": "-0.18R"},
    ]
)


def find_col(df, candidates):
    lower = {str(c).lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def load_first_parquet():
    for name in ["trades_final.parquet", "trades_full.parquet", "signals.parquet"]:
        path = DATA_DIR / name
        if path.exists():
            try:
                return pd.read_parquet(path), name
            except Exception as exc:
                st.warning(f"Could not read {name}: {exc}")
    return None, None


def add_period(df, date_col):
    period_col = find_col(df, ["period", "split", "sample", "dataset"])
    if period_col:
        return period_col
    if not date_col:
        return None
    dates = pd.to_datetime(df[date_col], errors="coerce")
    df["period"] = "Test"
    df.loc[dates <= "2024-06-30", "period"] = "Train"
    df.loc[(dates > "2024-06-30") & (dates <= "2025-06-30"), "period"] = "Validation"
    return "period"


def metric_card(label, value, note, tone="neutral"):
    color = "#f87171" if tone == "bad" else "#f9fafb"
    return f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value" style="color:{color}">{value}</div>
      <div class="metric-note">{note}</div>
    </div>
    """


def figure_priority(path):
    name = path.name.lower()
    if "test_equity" in name:
        return 0
    if "test_lift" in name or "bootstrap" in name:
        return 1
    if "score" in name or "quintile" in name or "avg_r" in name:
        return 2
    if "feature" in name or "importance" in name:
        return 5
    return 3


st.set_page_config(page_title="20 Gap Bars Dashboard", layout="wide")
st.markdown(
    """
    <style>
      #MainMenu {visibility: hidden;}
      footer {visibility: hidden;}
      body {background: linear-gradient(rgba(2,6,23,0.82), rgba(2,6,23,0.92)), url("https://us-east-1.linodeobjects.com/afr/2013/11/Wall-Street-e1599409978931.jpg") center center / cover fixed no-repeat; background-color: #0b1220;}
      .stApp, [data-testid="stAppViewContainer"], [data-testid="stAppViewContainer"] > .main {background: transparent !important; color: #e5e7eb;}
      section[data-testid="stSidebar"] {background: rgba(15,23,42,0.90); border-right: 1px solid #1e293b;}
      section[data-testid="stSidebar"] * {color: #e5e7eb;}
      section[data-testid="stSidebar"] [data-baseweb="select"] > div,
      section[data-testid="stSidebar"] [data-baseweb="input"],
      section[data-testid="stSidebar"] [data-baseweb="base-input"],
      [data-testid="stDateInput"] [data-baseweb="input"],
      [data-testid="stDateInput"] [data-baseweb="base-input"],
      [data-testid="stTextInput"] [data-baseweb="input"],
      [data-testid="stTextInput"] [data-baseweb="base-input"],
      [data-testid="stNumberInput"] [data-baseweb="input"],
      [data-testid="stNumberInput"] [data-baseweb="base-input"] {background: #111827 !important; border-color: #334155 !important; color: #f9fafb !important;}
      section[data-testid="stSidebar"] input,
      section[data-testid="stSidebar"] textarea,
      [data-testid="stDateInput"] input,
      [data-testid="stTextInput"] input,
      [data-testid="stNumberInput"] input {background: transparent !important; color: #f9fafb !important; -webkit-text-fill-color: #f9fafb !important; caret-color: #f9fafb; opacity: 1 !important;}
      [data-testid="stDateInput"] [data-baseweb="input"] *,
      [data-testid="stDateInput"] [data-baseweb="base-input"] *,
      section[data-testid="stSidebar"] [data-baseweb="select"] svg,
      section[data-testid="stSidebar"] [data-baseweb="input"] svg {color: #f9fafb !important; fill: #f9fafb !important; -webkit-text-fill-color: #f9fafb !important; opacity: 1 !important;}
      section[data-testid="stSidebar"] input::placeholder,
      [data-testid="stTextInput"] input::placeholder {color: #94a3b8 !important; -webkit-text-fill-color: #94a3b8 !important;}
      header[data-testid="stHeader"] {background: transparent;}
      .block-container {max-width: 1180px; padding-top: 4.5rem; padding-bottom: 3rem;}
      h1, h2, h3 {color: #f9fafb !important; text-shadow: 0 2px 14px rgba(0,0,0,0.75);}
      .eyebrow {font-size: 0.82rem; line-height: 1.4; letter-spacing: 0.12em; text-transform: uppercase; color: #93c5fd; font-weight: 800; margin-bottom: 0.35rem; text-shadow: 0 2px 10px rgba(0,0,0,0.8);}
      .subtitle {color: #e2e8f0; font-size: 1.02rem; margin-top: -0.35rem; text-shadow: 0 2px 10px rgba(0,0,0,0.8);}
      .metric-card {background: rgba(17,24,39,0.88); border: 1px solid #334155; border-radius: 16px; padding: 18px 18px 14px 18px; min-height: 118px; box-shadow: 0 10px 30px rgba(0,0,0,0.25);}
      .metric-label {font-size: 0.78rem; letter-spacing: 0.06em; text-transform: uppercase; color: #94a3b8; font-weight: 700;}
      .metric-value {font-size: 2.15rem; line-height: 1.05; font-weight: 800; margin-top: 8px;}
      .metric-note {color: #94a3b8; font-size: 0.9rem; margin-top: 6px;}
      .insight {background: #172554; border-left: 5px solid #60a5fa; border-radius: 12px; padding: 16px 18px; margin: 18px 0 8px 0; color: #dbeafe;}
      .takeaway {background: #020617; color: #f9fafb; border: 1px solid #334155; border-radius: 16px; padding: 20px 22px; margin-top: 22px;}
      .takeaway strong {color: #ffffff;}
      .small-note {color: #94a3b8; font-size: 0.9rem;}
      .ticker-tape {overflow: hidden; white-space: nowrap; background: #ffffff !important; opacity: 1 !important; filter: none !important; border: 1px solid #d1d5db; border-radius: 8px; padding: 10px 0; margin: 14px 0 18px 0; box-shadow: 0 8px 24px rgba(0,0,0,0.22);}
      .ticker-track {display: inline-block; padding-left: 100%; animation: ticker-scroll 90s linear infinite;}
      .ticker-tape:hover .ticker-track {animation-play-state: paused;}
      .ticker-item {display: inline-block; margin: 0 22px; font-size: 1.05rem; color: #111827;}
      .ticker-symbol {font-weight: 800; color: #111827;}
      .ticker-up {color: #16a34a; font-weight: 700;}
      .ticker-down {color: #dc2626; font-weight: 700;}
      @keyframes ticker-scroll {0% {transform: translateX(0);} 100% {transform: translateX(-100%);}}
      [data-testid="stMetric"] {background: rgba(2,6,23,0.90); border: 1px solid rgba(148,163,184,0.40); border-radius: 14px; padding: 12px 14px;}
      [data-testid="stMetricLabel"] {color: #e5e7eb !important; text-shadow: 0 2px 8px rgba(0,0,0,0.9);}
      [data-testid="stMetricValue"] {color: #ffffff !important; text-shadow: 0 2px 10px rgba(0,0,0,0.9);}
      [data-testid="stVegaLiteChart"] {background: rgba(2,6,23,0.80); border-radius: 14px; padding: 8px;}
      [data-testid="stCaptionContainer"] {color: #e5e7eb !important; text-shadow: 0 2px 8px rgba(0,0,0,0.9);}
      [data-testid="stDataFrame"] {background: #ffffff !important; border-radius: 12px; color: #111827 !important;}
      [data-testid="stDataFrame"] * {color: #111827 !important;}
      .white-table {width: 100%; border-collapse: collapse; background: #ffffff !important; opacity: 1 !important; filter: none !important; color: #111827 !important; border-radius: 12px; overflow: hidden; font-size: 1rem;}
      .white-table th, .white-table td {border: 1px solid #d1d5db; padding: 12px 14px; text-align: left; color: #111827 !important;}
      .white-table th {background: #f3f4f6 !important; font-weight: 800;}
      .white-table td {background: #ffffff !important;}
      [data-testid="stExpander"] {background: #111827; border: 1px solid #334155; border-radius: 12px;}
      [data-testid="stDateInput"] * {color: #111827 !important; -webkit-text-fill-color: #111827 !important; opacity: 1 !important;}
      [data-testid="stDateInput"] [data-testid="stWidgetLabel"],
      [data-testid="stDateInput"] [data-testid="stWidgetLabel"] * {color: #e5e7eb !important; -webkit-text-fill-color: #e5e7eb !important;}
      [data-testid="stDateInput"] [data-baseweb="input"],
      [data-testid="stDateInput"] [data-baseweb="base-input"],
      [data-testid="stDateInput"] [data-baseweb="datepicker"] {background: #ffffff !important;}
      [data-testid="stTextInput"] * {color: #111827 !important; -webkit-text-fill-color: #111827 !important; opacity: 1 !important;}
      [data-testid="stTextInput"] [data-testid="stWidgetLabel"],
      [data-testid="stTextInput"] [data-testid="stWidgetLabel"] * {color: #e5e7eb !important; -webkit-text-fill-color: #e5e7eb !important;}
      [data-testid="stTextInput"] [data-baseweb="input"],
      [data-testid="stTextInput"] [data-baseweb="base-input"] {background: #ffffff !important;}
      [data-testid="stTextInput"] input::placeholder {color: #4b5563 !important; -webkit-text-fill-color: #4b5563 !important; opacity: 1 !important;}
      section[data-testid="stSidebar"] [data-testid="stTextInput"] input,
      section[data-testid="stSidebar"] [data-testid="stTextInput"] [data-baseweb="input"] input,
      section[data-testid="stSidebar"] [data-testid="stTextInput"] [data-baseweb="base-input"] input {color: #111827 !important; -webkit-text-fill-color: #111827 !important; caret-color: #111827 !important; opacity: 1 !important;}
      section[data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder {color: #4b5563 !important; -webkit-text-fill-color: #4b5563 !important; opacity: 1 !important;}
      section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {background: #ffffff !important; border-color: #334155 !important;}
      section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] *,
      section[data-testid="stSidebar"] [data-testid="stSelectbox"] input {color: #111827 !important; -webkit-text-fill-color: #111827 !important; opacity: 1 !important;}
      section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-testid="stWidgetLabel"],
      section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-testid="stWidgetLabel"] * {color: #e5e7eb !important; -webkit-text-fill-color: #e5e7eb !important;}
      [data-baseweb="popover"] li, [data-baseweb="menu"] li {color: #111827 !important; -webkit-text-fill-color: #111827 !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="eyebrow">BANA 212 · Group B2 · Safe interactive demo</div>', unsafe_allow_html=True)
st.title("20 Gap Bars trading strategy")
st.markdown(
    '<div class="subtitle">414 S&P 500 stocks, 2021–2026 · Saved repo outputs only. Filters explore saved trades; the frozen headline does not change.</div>',
    unsafe_allow_html=True,
)


@st.cache_data(ttl=900, show_spinner=False)
def load_market_tape():
    # Lightweight demo tape: S&P 500 index plus a small set of large S&P 500 stocks.
    # Fetching all constituents on page load makes the demo slow.
    symbols = [
        ("S&P 500", "^GSPC"),
        ("AAPL", "AAPL"),
        ("MSFT", "MSFT"),
        ("NVDA", "NVDA"),
        ("AMZN", "AMZN"),
        ("GOOGL", "GOOGL"),
        ("META", "META"),
        ("BRK-B", "BRK-B"),
        ("AVGO", "AVGO"),
        ("JPM", "JPM"),
        ("LLY", "LLY"),
        ("V", "V"),
        ("XOM", "XOM"),
    ]
    items = []
    try:
        import yfinance as yf

        tickers = [symbol for _, symbol in symbols]
        data = yf.download(tickers, period="5d", interval="1d", auto_adjust=False, progress=False, threads=True)
        if data.empty:
            return []
        closes = data["Close"] if "Close" in data else data
        if isinstance(closes, pd.Series):
            closes = closes.to_frame(tickers[0])
        for label, symbol in symbols:
            if symbol not in closes:
                continue
            series = closes[symbol].dropna()
            if series.empty:
                continue
            latest = float(series.iloc[-1])
            previous = float(series.iloc[-2]) if len(series) > 1 else latest
            change = latest - previous
            pct = (change / previous * 100) if previous else 0.0
            items.append({"label": label, "price": latest, "change": change, "pct": pct})
    except Exception:
        return []
    return items


market_tape = load_market_tape()
if market_tape:
    tape_items = ""
    for item in market_tape:
        css_class = "ticker-up" if item["change"] >= 0 else "ticker-down"
        tape_items += (
            f'<span class="ticker-item"><span class="ticker-symbol">{item["label"]}</span> '
            f'{item["price"]:,.2f} <span class="{css_class}">{item["change"]:+,.2f} ({item["pct"]:+.2f}%)</span></span>'
        )
    st.markdown(
        f'<div class="ticker-tape"><div class="ticker-track">{tape_items}{tape_items}</div></div>',
        unsafe_allow_html=True,
    )
    st.caption("Lightweight S&P 500 demo ticker for context only. The backtest below still uses saved repo outputs.")
else:
    st.caption("Market ticker prices are unavailable right now. The backtest below still uses saved repo outputs.")

c1, c2, c3, c4 = st.columns(4)
c1.markdown(metric_card("Test · take every signal", "-0.17R", "612 test trades", "bad"), unsafe_allow_html=True)
c2.markdown(metric_card("Test · ML filter", "-0.18R", "EV rule, top half", "bad"), unsafe_allow_html=True)
c3.markdown(metric_card("ML lift", "-0.01R", "95% CI includes zero", "bad"), unsafe_allow_html=True)
c4.markdown(metric_card("Ranking AUC", "0.64", "Ranks signals, not profit"), unsafe_allow_html=True)

st.markdown(
    """
    <div class="insight"><strong>Verdict:</strong> the model can rank signals, but the ranking did not become out-of-sample profit.
    On the test period, the ML filter was about the same as taking every signal.</div>
    """,
    unsafe_allow_html=True,
)

st.subheader("Headline result")
st.markdown(HEADLINE.to_html(index=False, classes="white-table"), unsafe_allow_html=True)

st.sidebar.markdown("### Frozen audit trail")
st.sidebar.markdown(
    """
    **Setup:** at least 20 bars fully above/below EMA20, then first touch.  
    **Entry:** stop order 1¢ beyond signal bar, valid 3 sessions.  
    **Stop:** 1¢ beyond the other end. **Target:** streak extreme. **Exit:** day 15.  
    **Costs:** 0.10% round trip. **R:** P&L ÷ planned risk.  
    **Splits:** Train 2021-01→2024-06 · Validation 2024-07→2025-06 · Test 2025-07→2026-11.
    """
)

st.subheader("Why AUC did not become profit")
m1, m2, m3 = st.columns(3)
m1.metric("Validation AUC", "0.642", "GradBoost")
m2.metric("Test ML filter", "-0.18R", "EV rule, top half")
m3.metric("Test lift", "-0.01R", "95% CI includes zero")
st.markdown(
    """
    <div class="insight"><strong>Plain English:</strong> the model ranks signals better than random, but ranking is not the same as expectancy.
    On the frozen test split, the ML filter did not improve average R after costs.</div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Model story and limitations"):
    st.markdown(
        """
        - Gradient boosting was selected on validation; AUC was about **0.64**.
        - Ranking by win probability can raise win rate without raising average R.
        - EV ranking looked better on validation, but the test lift was **-0.01R**, with a confidence interval including zero.
        - Limits: saved S&P 500 universe, daily bars only, fixed costs, no live execution/slippage model, and no new signals from Dec 1 prices in this demo.
        """
    )

st.subheader("Revised demo rules")
st.markdown(
    """
    <div class="insight"><strong>Rule fix:</strong> do not change the frozen test after seeing it. The fix is a stricter gate before deployment:
    stop or rethink the setup if validation lift is not clearly positive after costs.</div>
    """,
    unsafe_allow_html=True,
)
r1, r2, r3 = st.columns(3)
r1.markdown("**Gate 1 — Stop rule**\n\nIf the validation lift CI includes zero, do not deploy the filter.")
r2.markdown("**Gate 2 — Threshold rule**\n\nChoose θ by walk-forward lower confidence bound, not best R; stress-test by removing the best month.")
r3.markdown("**Gate 3 — Bootstrap rule**\n\nResample by date, not by trade, because same-day trades are correlated.")
st.markdown(
    """
    **Bias check:** survivorship bias likely makes −0.17R too optimistic; stop-first is conservative; costs/slippage hit every trade and matter most.
    Note: the headline R figures are before costs; after the 0.10% round-trip cost the test average is about −0.22R.
    """
)

# =====================================================================
# Rule lab: the Group 2 Model 1 target vs a fixed 1R stop / kR target, on fresh Yahoo prices
# =====================================================================


def fmt_rule_table(t):
    t = t.copy()
    for c in ["Win rate", "Break-even win rate", "Target hit"]:
        t[c] = (t[c] * 100).map(lambda v: f"{v:.1f}%" if pd.notna(v) else "—")
    for c in ["Avg R (before costs)", "Avg R (after costs)"]:
        t[c] = t[c].map(lambda v: f"{v:+.3f}R")
    t["Total R (after costs)"] = t["Total R (after costs)"].map(lambda v: f"{v:+.1f}R")
    return t


@st.cache_resource(ttl=6 * 3600, show_spinner=False)
def rule_lab_data(n_tickers):
    import rule_lab as rl

    return rl.build_dataset(n_tickers)


st.subheader("Rule lab: fixed 1R stop vs fixed R target, on fresh Yahoo prices")
st.markdown(
    """
    <div class="insight"><strong>The idea being tested:</strong> The Group 2 Model 1 stop is already 1R (one tick beyond the signal bar).
    What differs is the target. The frozen rule exits at the streak extreme, which is a different distance on every trade
    (median about 1.5R). The alternative fixes it at a set multiple of risk, e.g. <strong>3.4R</strong>.
    With a 1R loss and a 3.4R win, the strategy breaks even at a win rate of 1 / (1 + 3.4) ≈ <strong>22.7%</strong> before costs.
    A wider target only helps if the win rate falls by less than that.</div>
    """,
    unsafe_allow_html=True,
)

lab_ok = (APP_DIR / "rule_lab.py").exists() and (DATA_DIR / "universe.csv").exists()
if not lab_ok:
    st.info("Rule lab needs rule_lab.py and data/processed/universe.csv beside this app.")
else:
    l1, l2, l3 = st.columns([1.2, 1, 1])
    target_r = l1.slider("Fixed target (R)", min_value=1.0, max_value=5.0, value=3.4, step=0.1)
    universe_size = l2.selectbox("Tickers", ["All (414)", "First 200", "First 100", "First 50"], index=0)
    n_map = {"All (414)": None, "First 200": 200, "First 100": 100, "First 50": 50}
    run = l3.button("Download fresh prices and run", use_container_width=True)
    if run:
        st.session_state["lab_n"] = n_map[universe_size]

    if "lab_n" in st.session_state:
        import rule_lab as rl

        try:
            with st.spinner("Downloading fresh daily prices from Yahoo Finance and rebuilding signals (about a minute the first time)…"):
                ind, signals, spy, vix, universe = rule_lab_data(st.session_state["lab_n"])
        except Exception as exc:
            st.error(f"Could not download fresh prices: {exc}")
        else:
            st.caption(
                f"Prices up to **{ind['date'].max():%d %b %Y}** · {ind['ticker'].nunique()} tickers · "
                f"{len(signals):,} signals · entry window 3 sessions, time exit day 15, 0.10% round-trip cost. "
                "Same signals and entries for both rules; only the target differs."
            )
            table, runs = rl.compare_rules(signals, ind, target_r)
            st.markdown(fmt_rule_table(table).to_html(index=False, classes="white-table"), unsafe_allow_html=True)

            chart_df = table[table["Period"] != "All"][["Rule", "Period", "Avg R (after costs)"]]
            bars = (
                alt.Chart(chart_df)
                .mark_bar()
                .encode(
                    x=alt.X("Period:N", sort=rl.PERIOD_ORDER, title=None),
                    xOffset="Rule:N",
                    y=alt.Y("Avg R (after costs):Q", title="Average R per trade, after costs"),
                    color=alt.Color("Rule:N", scale=alt.Scale(range=["#60a5fa", "#f59e0b"]),
                                    legend=alt.Legend(orient="top", title=None, labelColor="#e5e7eb")),
                    tooltip=["Rule", "Period", alt.Tooltip("Avg R (after costs):Q", format="+.3f")],
                )
                .properties(height=300)
            )
            st.altair_chart(
                (bars + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#94a3b8").encode(y="y:Q"))
                .configure(background="transparent")
                .configure_axis(labelColor="#cbd5e1", titleColor="#e5e7eb", gridColor="#334155",
                                domainColor="#475569", tickColor="#475569")
                .configure_view(stroke="transparent"),
                use_container_width=True,
            )

            # automatic, honest verdict on the test period
            tt = table.set_index(["Rule", "Period"])["Avg R (after costs)"]
            rules = table["Rule"].unique()
            if (rules[0], "Test") in tt.index and (rules[1], "Test") in tt.index:
                a, b = tt[(rules[0], "Test")], tt[(rules[1], "Test")]
                tr_a = tt.get((rules[0], "Train"), np.nan)
                tr_b = tt.get((rules[1], "Train"), np.nan)
                better_train = "better" if tr_b > tr_a else "worse"
                st.markdown(
                    f"""<div class="takeaway"><strong>Read-out:</strong> on the training period the {target_r:g}R target was
                    {better_train} than the Group 2 Model 1 rule ({tr_b:+.3f}R vs {tr_a:+.3f}R per trade). On the test period it made
                    <strong>{b:+.3f}R</strong> per trade after costs, vs <strong>{a:+.3f}R</strong> for the Group 2 Model 1 rule
                    ({b - a:+.3f}R difference). {"Both are still negative, so neither rule is worth trading on this evidence." if max(a, b) <= 0 else "Treat a positive test result as a hypothesis to confirm on the fresh period, not a green light."}</div>""",
                    unsafe_allow_html=True,
                )
            st.caption(
                "Discipline: choose the target on Train (and confirm on Validation). If you move the slider until the Test row looks good, "
                "the Test row stops being an honest check. The 'Fresh' row only has trades signalled and closed after the project's data ended."
            )

            with st.expander("Why winners and losers can't be kept equal: win rate vs target (training period)"):
                sweep = rl.target_sweep(signals, ind)
                long_sweep = sweep.melt(
                    id_vars="Target (R)", value_vars=["Win rate", "Break-even win rate"], var_name="Series", value_name="Rate"
                )
                sweep_chart = (
                    alt.Chart(long_sweep)
                    .mark_line(point=True, strokeWidth=2)
                    .encode(
                        x=alt.X("Target (R):Q", title="Fixed target, in R"),
                        y=alt.Y("Rate:Q", axis=alt.Axis(format="%"), title="Win rate"),
                        color=alt.Color("Series:N", scale=alt.Scale(range=["#94a3b8", "#22c55e"]),
                                        legend=alt.Legend(orient="top", title=None, labelColor="#e5e7eb")),
                        strokeDash=alt.condition("datum.Series == 'Break-even win rate'", alt.value([5, 4]), alt.value([0])),
                    )
                    .properties(height=280)
                    .configure(background="transparent")
                    .configure_axis(labelColor="#cbd5e1", titleColor="#e5e7eb", gridColor="#334155",
                                    domainColor="#475569", tickColor="#475569")
                    .configure_view(stroke="transparent")
                )
                st.altair_chart(sweep_chart, use_container_width=True)
                show = sweep.copy()
                show["Win rate"] = (show["Win rate"] * 100).round(1).astype(str) + "%"
                show["Break-even win rate"] = (show["Break-even win rate"] * 100).round(1).astype(str) + "%"
                show["Target hit"] = (show["Target hit"] * 100).round(1).astype(str) + "%"
                show["Avg R (after costs)"] = show["Avg R (after costs)"].map(lambda v: f"{v:+.3f}R")
                st.markdown(show.to_html(index=False, classes="white-table"), unsafe_allow_html=True)
                st.caption(
                    "The market sets the win rate, not the trader: the further the target, the fewer trades reach it. "
                    "Break-even is the actual one after costs: many 'wins' are small time exits on day 15, not full-target wins, "
                    "so it sits well above the textbook 1 / (1 + target). A target only pays when the green line stays above the dashed line."
                )

            st.markdown("**Newest signals on fresh prices (paper only)**")
            recent = rl.latest_signals(signals, ind, target_r, n_sessions=5)
            if recent.empty:
                st.info("No new 20-gap-bar signals in the last 5 trading sessions.")
            else:
                scores = rl.score_with_frozen_model(
                    signals[signals["signal_date"].isin(recent["signal_date"].unique())], ind, spy, vix, universe
                )
                if scores is not None:
                    recent = recent.merge(scores, on=["ticker", "signal_date", "direction"], how="left")
                recent["signal_date"] = pd.to_datetime(recent["signal_date"]).dt.date
                recent["risk_pct"] = (recent["risk_pct"] * 100).round(2).astype(str) + "%"
                st.dataframe(recent.round(3), use_container_width=True, hide_index=True)
                st.caption(
                    "Planned orders for the next session(s): entry stop, 1R stop and the fixed target. "
                    "p_win_model1 / ev_model1 come from the frozen model, which was trained on the Group 2 Model 1 streak-extreme target, "
                    "so they are win odds for that rule, not for the fixed target, and the test showed the ranking did not add profit. "
                    "Not trading advice."
                )


# =====================================================================
# Model lab: rule filters, more indicators and Group 2 Model 2
# =====================================================================


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def model_lab_run(n_tickers, long_only, min_risk_atr, spy_trend, target_r, select_features):
    import model_lab as ml

    ind, signals, spy, vix, universe = rule_lab_data(n_tickers)
    res = ml.run_all(ind, signals, spy, vix, universe, long_only, min_risk_atr, spy_trend,
                     target_r, select_features)
    filters = ml.filter_effect(signals, ind, spy, vix, target_r)
    table = ml.results_table(res["scored"])
    lifts = {}
    for col in ["ev_model2", "pred_r_model2r", "ev_model1"]:
        for pname, _, _ in ml.PERIOD_GROUPS[:3]:
            lifts[(col, pname)] = ml.lift_ci(res["scored"], col, pname)
    return {"filters": filters, "table": table, "lifts": lifts, "features": ml.feature_counts(res["log"]),
            "newest": res["newest"], "n_signals": res["n_signals"], "n_filtered": res["n_filtered"],
            "n_trades": len(res["data"]), "n_windows": len(res["log"]),
            "last_date": ind["date"].max()}


def pct(v):
    return f"{v * 100:.1f}%" if pd.notna(v) else "—"


def rfmt(v):
    return f"{v:+.3f}R" if pd.notna(v) else "—"


st.subheader("Model lab: rule filters, more indicators and Group 2 Model 2")
st.markdown(
    """
    <div class="insight"><strong>Why Group 2 Model 1 did not turn AUC into profit:</strong> it was trained to predict
    "net return &gt; 0", so a +0.1R time exit counted the same as a full-target win, and its probabilities were not calibrated
    before they went into the EV formula. <strong>Group 2 Model 2</strong> predicts the three outcomes separately (target, stop,
    time exit), calibrates the probabilities, and values each outcome by what it really paid in the training window.
    It also gets 16 new indicators (RSI, ADX, MACD, Bollinger %B, strength vs SPY and vs its sector, 52-week room, volatility rank…)
    and is retrained every 6 months on trades that had already closed, starting in 2013. Prices go back to 2010, so
    <strong>2013–2020 is a hold-out the project never touched</strong>.</div>
    """,
    unsafe_allow_html=True,
)
if not ((APP_DIR / "model_lab.py").exists() and lab_ok):
    st.info("Model lab needs model_lab.py, rule_lab.py and data/processed/universe.csv beside this app.")
else:
    f1, f2, f3 = st.columns(3)
    ml_long = f1.checkbox("Long only", value=True)
    ml_spy = f2.checkbox("Trade with the SPY trend (EMA50)", value=True)
    ml_sel = f3.checkbox("Feature selection (top 12 per window)", value=True)
    g1, g2, g3 = st.columns([1.2, 1.2, 1])
    ml_risk = g1.slider("Minimum stop distance (× ATR)", 0.0, 1.5, 0.5, 0.1)
    ml_target_choice = g2.selectbox("Target", ["Streak extreme (Model 1 rule)", f"Fixed {target_r:g}R (from the slider above)"])
    ml_target = None if ml_target_choice.startswith("Streak") else float(target_r)
    if g3.button("Run Model lab", use_container_width=True):
        st.session_state.setdefault("lab_n", n_map[universe_size])
        st.session_state["model_lab"] = True
    st.caption("Defaults (long only, stop ≥ 0.5 ATR, SPY trend, streak-extreme target, feature selection) were fixed before "
               "any result was seen. Changing them after looking at the hold-out turns it into another training set.")

    if st.session_state.get("model_lab"):
        try:
            with st.spinner("Downloading prices (2009–today), building indicators and retraining the models window by window… "
                            "this can take 2–4 minutes the first time."):
                out = model_lab_run(st.session_state["lab_n"], ml_long, ml_risk, ml_spy, ml_target, ml_sel)
        except Exception as exc:
            st.error(f"Model lab failed: {exc}")
        else:
            st.caption(f"Prices up to **{out['last_date']:%d %b %Y}** · {out['n_signals']:,} signals since 2010 · "
                       f"{out['n_filtered']:,} pass the filters · {out['n_trades']:,} filled trades · "
                       f"{out['n_windows']} walk-forward windows.")

            st.markdown("**1. What the rule filters do on their own (no model, average R after costs)**")
            fe = out["filters"].pivot(index="Filters", columns="Period", values="Avg R (after costs)")
            fe = fe.reindex(["No filters", "+ long only", "+ stop ≥ 0.5 ATR", "+ SPY above EMA50"])
            fe = fe[[p for p, _, _ in __import__("model_lab").PERIOD_GROUPS if p in fe.columns]]
            nt = out["filters"].pivot(index="Filters", columns="Period", values="Trades").reindex(fe.index)[fe.columns]
            shown = fe.copy().astype(object)
            for c in fe.columns:
                shown[c] = [f"{rfmt(v)} ({int(n):,})" if pd.notna(n) else "—" for v, n in zip(fe[c], nt[c])]
            st.markdown(shown.reset_index().to_html(index=False, classes="white-table"), unsafe_allow_html=True)
            st.caption("Each row adds one filter to the row above. Trade counts in brackets. The stop filter uses 0.5 ATR here "
                       "whatever the slider says, so the rows are comparable.")

            st.markdown("**2. Models, scored walk-forward (each trade scored by a model trained only on earlier, closed trades)**")
            tbl = out["table"].copy()
            tbl["Share taken"] = tbl["Share taken"].map(pct)
            tbl["Win rate"] = tbl["Win rate"].map(pct)
            tbl["Avg R (after costs)"] = tbl["Avg R (after costs)"].map(rfmt)
            tbl["Total R (after costs)"] = tbl["Total R (after costs)"].map(lambda v: f"{v:+.1f}R")
            st.markdown(tbl.to_html(index=False, classes="white-table"), unsafe_allow_html=True)

            chart_m = out["table"][["Period", "Strategy", "Avg R (after costs)"]].dropna()
            chart_m = chart_m[~chart_m["Period"].str.startswith("Fresh")]
            mbars = (
                alt.Chart(chart_m)
                .mark_bar()
                .encode(
                    x=alt.X("Period:N", sort=[p for p, _, _ in __import__("model_lab").PERIOD_GROUPS], title=None,
                            axis=alt.Axis(labelAngle=0, labelLimit=220)),
                    xOffset="Strategy:N",
                    y=alt.Y("Avg R (after costs):Q", title="Average R per trade, after costs"),
                    color=alt.Color("Strategy:N", scale=alt.Scale(range=["#94a3b8", "#60a5fa", "#22c55e", "#f59e0b"]),
                                    legend=alt.Legend(orient="top", title=None, labelColor="#e5e7eb", labelLimit=320, columns=2)),
                    tooltip=["Period", "Strategy", alt.Tooltip("Avg R (after costs):Q", format="+.3f")],
                )
                .properties(height=320)
            )
            st.altair_chart(
                (mbars + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#e5e7eb").encode(y="y:Q"))
                .configure(background="transparent")
                .configure_axis(labelColor="#cbd5e1", titleColor="#e5e7eb", gridColor="#334155",
                                domainColor="#475569", tickColor="#475569")
                .configure_view(stroke="transparent"),
                use_container_width=True,
            )

            st.markdown("**3. Does the model add anything? Lift vs taking every filtered signal, 95% CI (bootstrap by date)**")
            names = {"ev_model2": "Model 2", "pred_r_model2r": "Model 2-R", "ev_model1": "Model 1 method"}
            lift_rows = []
            for (col, pname), r in out["lifts"].items():
                lift_rows.append({"Model": names[col], "Period": pname, "Lift": rfmt(r["lift"]),
                                  "95% CI": f"[{r['lo']:+.3f}, {r['hi']:+.3f}]" if pd.notna(r["lo"]) else "—",
                                  "Clearly positive?": "yes" if pd.notna(r["lo"]) and r["lo"] > 0 else "no"})
            st.markdown(pd.DataFrame(lift_rows).to_html(index=False, classes="white-table"), unsafe_allow_html=True)

            hold = __import__("model_lab").PERIOD_GROUPS[0][0]
            r2 = out["lifts"][("ev_model2", hold)]
            base = out["table"][(out["table"]["Period"] == hold) & (out["table"]["Strategy"].str.startswith("All"))]
            base_r = base["Avg R (after costs)"].iloc[0] if len(base) else np.nan
            m2 = out["table"][(out["table"]["Period"] == hold) & (out["table"]["Strategy"].str.startswith("Model 2 ("))]
            m2_r = m2["Avg R (after costs)"].iloc[0] if len(m2) else np.nan
            if pd.notna(r2["lift"]):
                verdict = ("The lift is clearly above zero on the hold-out, which is the first real evidence the filter helps. "
                           "Confirm it on the Fresh period before trusting it."
                           if r2["lo"] > 0 else
                           "The confidence interval includes zero, so the hold-out does not show that Model 2 adds profit.")
                st.markdown(
                    f"""<div class="takeaway"><strong>Read-out (2013–2020 hold-out):</strong> with the filters, taking every signal made
                    <strong>{rfmt(base_r)}</strong> per trade after costs; Model 2 made <strong>{rfmt(m2_r)}</strong>
                    (lift {rfmt(r2['lift'])}, 95% CI [{r2['lo']:+.3f}, {r2['hi']:+.3f}]). {verdict}
                    The universe is today's S&amp;P 500 members, so earlier years carry more survivorship bias.</div>""",
                    unsafe_allow_html=True,
                )

            with st.expander("Which indicators separate winners from losers? (how often each was picked across windows)"):
                fc = out["features"].head(20).copy()
                fc["Share"] = fc["Share"].map(pct)
                fc["New indicator"] = fc["New indicator"].map({True: "new", False: ""})
                st.markdown(fc.to_html(index=False, classes="white-table"), unsafe_allow_html=True)
                st.caption("Picked by permutation importance on the latest quarter of each training window (log loss on the "
                           "three outcomes). A feature picked in most windows is a stable signal; one picked rarely is probably noise. "
                           "Earnings dates are not included: Yahoo serves them one ticker at a time, which is too slow for this demo.")

            st.markdown("**Newest signals scored by Model 2 (paper only)**")
            nw = out["newest"]
            if nw is None or nw.empty:
                st.info("No signals passing the filters in the last 5 trading sessions.")
            else:
                nw = nw.copy()
                nw["signal_date"] = pd.to_datetime(nw["signal_date"]).dt.date
                st.dataframe(nw.round(3), use_container_width=True, hide_index=True)
                st.caption("Model 2 fitted on every closed trade so far. EV is in R after costs for the chosen target. "
                           "A paper demo of how the model would be used, not trading advice.")

df, loaded_name = load_first_parquet()
if df is None:
    st.info("No processed parquet file was found beside this app. Copy this file into the repo root so it can read data/processed/trades_final.parquet.")
else:
    r_col = find_col(df, ["R", "r", "return_r", "r_multiple", "profit_r", "outcome_r", "result_r"])
    date_col = find_col(df, ["signal_date", "entry_date", "date", "exit_date", "trade_date"])
    work = df.copy()
    period_col = add_period(work, date_col) if date_col else find_col(work, ["period", "split", "sample"])

    if r_col:
        work[r_col] = pd.to_numeric(work[r_col], errors="coerce")
        work = work.dropna(subset=[r_col])
        work["win"] = (work[r_col] > 0).astype(int)
        if date_col:
            work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
            work = work.sort_values(date_col)

        st.sidebar.header("Explore saved trades")
        st.sidebar.caption("Safe filters only. These do not rerun the backtest or change the frozen test result.")
        filtered = work.copy()

        if period_col:
            period_order = ["Train", "Validation", "Test"]
            available_periods = [p for p in period_order if p in set(filtered[period_col].astype(str))]
            if not available_periods:
                available_periods = sorted(filtered[period_col].astype(str).unique())
            selected_periods = st.sidebar.multiselect("Period", available_periods, default=available_periods)
            filtered = filtered[filtered[period_col].astype(str).isin(selected_periods)]

        if date_col and filtered[date_col].notna().any():
            min_date = filtered[date_col].min().date()
            max_date = filtered[date_col].max().date()
            chosen_dates = st.sidebar.date_input("Signal date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
            if isinstance(chosen_dates, tuple) and len(chosen_dates) == 2:
                start_date, end_date = chosen_dates
                filtered = filtered[(filtered[date_col].dt.date >= start_date) & (filtered[date_col].dt.date <= end_date)]

        ticker_col = find_col(filtered, ["ticker", "symbol"])
        if ticker_col:
            ticker_options = ["All tickers"] + sorted(work[ticker_col].dropna().astype(str).unique().tolist())
            selected_ticker = st.sidebar.selectbox("Ticker", ticker_options, index=0)
            if selected_ticker != "All tickers":
                filtered = filtered[filtered[ticker_col].astype(str) == selected_ticker]

        score_col = find_col(filtered, ["ev", "expected_value", "pred_r", "predicted_r", "p_win", "prob_win", "model_score"])
        if score_col:
            filtered[score_col] = pd.to_numeric(filtered[score_col], errors="coerce")
            keep_pct = st.sidebar.slider(f"Keep top % by {score_col}", min_value=10, max_value=100, value=100, step=5)
            if keep_pct < 100 and filtered[score_col].notna().any():
                cutoff = filtered[score_col].quantile(1 - keep_pct / 100)
                filtered = filtered[filtered[score_col] >= cutoff]
            st.sidebar.caption("Score filter uses saved scores only; it is exploratory, not a new frozen test.")

        filtered = filtered.sort_values(date_col) if date_col else filtered
        filtered["trade"] = range(1, len(filtered) + 1)
        filtered["cum_R"] = filtered[r_col].cumsum()

        st.subheader("Explore saved trades")
        if filtered.empty:
            st.info("No saved trades match those filters.")
        else:
            m1, m2, m2b, m3, m4 = st.columns(5)
            m1.metric("Trades shown", f"{len(filtered):,}")
            m2.metric("Average R", f"{filtered[r_col].mean():.3f}R")
            if {"fill_price", "planned_entry", "stop"} <= set(filtered.columns):
                cost_r = 0.001 * filtered["fill_price"] / (filtered["planned_entry"] - filtered["stop"]).abs()
                m2b.metric("Avg R after costs", f"{(filtered[r_col] - cost_r).mean():.3f}R")
            m3.metric("Win rate", f"{filtered['win'].mean() * 100:.1f}%")
            m4.metric("Total R", f"{filtered[r_col].sum():.1f}R")

            chart_data = filtered[["trade", "cum_R"]].copy()
            line = (
                alt.Chart(chart_data)
                .mark_line(color="#1f6feb", strokeWidth=2)
                .encode(
                    x=alt.X("trade:Q", title="Trade number in filtered view"),
                    y=alt.Y("cum_R:Q", title="Cumulative R"),
                )
                .properties(height=330)
            )
            zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#94a3b8", strokeDash=[5, 5]).encode(y="y:Q")
            chart = (line + zero).configure(background="transparent").configure_axis(
                labelColor="#cbd5e1", titleColor="#e5e7eb", gridColor="#334155", domainColor="#475569", tickColor="#475569"
            ).configure_view(stroke="transparent")
            st.altair_chart(chart, use_container_width=True)

            with st.expander("Filtered summary and sample rows"):
                if period_col:
                    summary = (
                        filtered.groupby(period_col)
                        .agg(trades=(r_col, "size"), avg_R=(r_col, "mean"), win_rate=("win", "mean"))
                        .reindex(["Train", "Validation", "Test"])
                        .dropna(how="all")
                        .reset_index()
                    )
                    summary["avg_R"] = summary["avg_R"].round(3)
                    summary["win_rate"] = (summary["win_rate"] * 100).round(1).astype(str) + "%"
                    st.caption("Exploratory filtered view from trades_final.parquet. The headline table uses the frozen split after boundary drops.")
                    st.dataframe(summary, use_container_width=True, hide_index=True)
                show_cols = [c for c in [date_col, ticker_col, period_col, r_col, "win", score_col] if c and c in filtered.columns]
                st.dataframe(filtered[show_cols].head(20), use_container_width=True, hide_index=True)

        paper_source = work.copy()
        paper_source = paper_source.sort_values(date_col) if date_col else paper_source
        if date_col and paper_source[date_col].notna().any():
            st.subheader("Paper demo")
            st.caption("Historical paper demo only. Pick a demo date; the app shows the next saved signals after that date. Sidebar filters explore saved trades only and do not limit this demo. This is not live market data and not trading advice.")
            all_min_date = work[date_col].min().date()
            all_max_date = work[date_col].max().date()
            unique_demo_dates = sorted(work[date_col].dt.date.unique())
            max_demo_date = unique_demo_dates[-2] if len(unique_demo_dates) > 1 else all_max_date
            default_demo_date = pd.Timestamp("2025-07-01").date()
            if default_demo_date < all_min_date or default_demo_date > max_demo_date:
                default_demo_date = all_min_date
            p1, p2 = st.columns(2)
            demo_date = p1.date_input("Demo date", value=default_demo_date, min_value=all_min_date, max_value=max_demo_date)
            paper_n = p2.slider("Next paper signals", min_value=5, max_value=50, value=20, step=5)
            paper = paper_source[paper_source[date_col].dt.date > demo_date].head(paper_n).copy()
            if paper.empty:
                st.info("No saved signals after that demo date. Choose an earlier demo date.")
            else:
                paper["paper_trade"] = range(1, len(paper) + 1)
                paper["paper_cum_R"] = paper[r_col].cumsum()
                q1, q2, q3, q4 = st.columns(4)
                q1.metric("Paper signals", f"{len(paper):,}")
                q2.metric("Paper average R", f"{paper[r_col].mean():.3f}R")
                q3.metric("Paper win rate", f"{paper['win'].mean() * 100:.1f}%")
                q4.metric("Paper total R", f"{paper[r_col].sum():.1f}R")
                paper_line = (
                    alt.Chart(paper[["paper_trade", "paper_cum_R"]])
                    .mark_line(color="#b45309", strokeWidth=2)
                    .encode(
                        x=alt.X("paper_trade:Q", title="Paper signal number"),
                        y=alt.Y("paper_cum_R:Q", title="Paper cumulative R"),
                    )
                    .properties(height=260)
                )
                paper_zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#94a3b8", strokeDash=[5, 5]).encode(y="y:Q")
                paper_chart = (paper_line + paper_zero).configure(background="transparent").configure_axis(
                    labelColor="#cbd5e1", titleColor="#e5e7eb", gridColor="#334155", domainColor="#475569", tickColor="#475569"
                ).configure_view(stroke="transparent")
                st.altair_chart(paper_chart, use_container_width=True)
                paper_cols = [c for c in [date_col, ticker_col, period_col, r_col, "win"] if c and c in paper.columns]
                st.dataframe(paper[paper_cols], use_container_width=True, hide_index=True)
    else:
        st.warning("The loaded parquet file does not have an obvious R column, so only the headline table is shown.")

figure_paths = []
for folder in ["figures_final", "figures", "figures_full"]:
    folder_path = APP_DIR / folder
    if folder_path.exists():
        figure_paths.extend(folder_path.glob("*.png"))
        figure_paths.extend(folder_path.glob("*.jpg"))
figure_paths = sorted(figure_paths, key=lambda p: (figure_priority(p), p.name.lower()))

if figure_paths:
    st.subheader("Key saved figures")
    for path in figure_paths[:3]:
        st.image(str(path), caption=path.name, use_container_width=True)
    if len(figure_paths) > 3:
        with st.expander("More saved figures"):
            for path in figure_paths[3:]:
                st.image(str(path), caption=path.name, use_container_width=True)

selection_path = APP_DIR / "selection.json"
if selection_path.exists():
    with st.expander("Frozen model selection"):
        try:
            st.json(json.loads(selection_path.read_text()))
        except Exception as exc:
            st.warning(f"Could not read selection.json: {exc}")

st.markdown(
    """
    <div class="takeaway"><strong>Takeaway:</strong> predicting wins is not the same as predicting profit.
    The setup loses under strict rules, and the validation gain from the ML filter did not survive the test period.</div>
    """,
    unsafe_allow_html=True,
)
