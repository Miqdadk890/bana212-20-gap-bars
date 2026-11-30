# Twenty gap bars: can machine learning filter a price-action setup?

BANA 212 · Group B2 · Ning Zhu, Eli Zhou, Rachel Zeh, Miqdad Ali Khan

We backtest Al Brooks's "20 gap bars" setup on 414 S&P 500 stocks (2021 – Nov 2026)
and ask whether a machine-learning filter, using only what is known when the signal appears,
can pick the signals worth taking.

**Short answer.** The model can rank signals (AUC 0.64 on validation and 0.64 on test),
but ranking did not turn into profit out of sample: taking every signal earns −0.17R per trade on the test period,
and the ML filter −0.18R (lift −0.01R, 95% CI [−0.11, +0.09]).

## The setup

- **Signal:** at least 20 consecutive daily bars entirely above (below) the 20-day EMA, then the first bar that touches the EMA.
- **Entry:** buy stop $0.01 above the signal bar's high (sell stop below its low for shorts), valid for up to 3 sessions.
- **Stop:** $0.01 beyond the signal bar's other end. **Target:** the streak's extreme. **Time exit:** close of day 15.
- Same-bar stop and target counts as a stop. Costs: 0.1% per round trip.
- Results are in **R**: profit or loss divided by the planned risk (entry − stop).

Source: Brooks, A. (2012). *Trading Price Action Trading Ranges*, Wiley, ch. 13 and 27.

## Repository layout

| Path | What it is |
|---|---|
| `strategy.py` | Universe, download, cleaning, EMA20 / ATR14, signal detection, trade simulation |
| `features.py` | The 26 features known at the signal close, plus market context (SPY, VIX) |
| `assemble.py` | One row per setup, data dictionary, descriptive statistics and charts |
| `experiments.py` | Simulation with adjustable rules (target distance, entry window, directions) for rule tests |
| `ml.py` | Chronological split, model tuning, decision rules, bootstrap inference |
| `ml_plots.py` | Charts for model selection and test results |
| `01` – `11` notebooks | The analysis, in order (below) |
| `data_dictionary.md` | Every column of the dataset, and when it becomes known |
| `selection.json`, `model_a.joblib`, `model_b.joblib` | Models and thresholds frozen before the test run |
| `figures*/` | Charts saved by the notebooks |
| `data/processed/` | Small derived files needed to rerun notebooks 08 – 11 (see Data) |

## Notebooks, in run order

| Notebook | Step |
|---|---|
| `01_download` | S&P 500 members before 2021; daily prices from Yahoo Finance, plus SPY and ^VIX |
| `02_clean` | Cleaning rules, developed on a 56-ticker sample |
| `03_indicators` | EMA20 and ATR14 |
| `04_signals` | Signal detection and a plotted example (AAPL, Dec 2021) |
| `05_simulation` | Trade simulation on the sample |
| `06_full_universe` | Cleaning and indicators on all 414 tickers |
| `07_features_baseline` | Features, final dataset and the baseline under Brooks's original rules |
| `08_rule_experiments` | One rule change at a time, training period only; final rules and `trades_final.parquet` |
| `09_ml_select` | Tune three classifiers (time-series CV), pick by validation AUC, choose rule and cut-off on validation, freeze |
| `10_ml_test` | Test period, run once with the frozen choices |
| `11_post_hoc_checks` | Descriptive checks after the test run; nothing here changed any choice |
| `99_export_deck_examples` | Exports example trades for the slides; not part of the analysis |

## Research design

- **Split by date:** train 2021-01 – 2024-06 (1,609 trades), validation 2024-07 – 2025-06 (424), test 2025-07 – 2026-11 (612).
  Trades still open at a boundary are dropped (15 trades).
- **Rule tests** use the training period only. One rule changed: the entry order waits up to 3 days instead of 1.
- **Model tuning** uses 4-fold time-series cross-validation inside the training period, scored by AUC.
  Logistic regression, random forest and gradient boosting each keep their best settings.
- **Validation** picks the classifier (best AUC: gradient boosting), the ranking rule
  (expected value EV = p × reward/risk − (1 − p), not p alone) and the cut-off
  (highest average R while keeping at least 25% of trades: the top half by EV).
- **Test** is opened once. Lift is reported with a bootstrap 95% CI (10,000 resamples).
- A regressor that predicts R directly (method B) and a one-line rule on planned reward/risk are kept as comparisons.

## Main results

| Period | Take every signal | ML filter (EV, top half) |
|---|---|---|
| Train | −0.12R, 95% CI [−0.18, −0.05] | — |
| Validation | +0.12R [−0.03, +0.26] | +0.25R |
| Test | −0.17R [−0.28, −0.07] | −0.18R (lift −0.01, CI [−0.11, +0.09]) |

## Data

Raw prices (`data/raw/`) and the price tables (`data/processed/prices_*.parquet`) are not in the repository;
notebooks 01 – 06 rebuild them from Yahoo Finance. The repository includes `universe.csv`, `signals.parquet`,
`trades_full.parquet` and `trades_final.parquet`, which are enough to rerun notebooks 09 – 11.
Notebook 08 needs `prices_ind_full.parquet` from notebook 06.

Prices are downloaded live, so a fresh download may differ slightly from ours as Yahoo revises adjusted prices.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Run the notebooks from the repository root, so that `import strategy` and the other modules work.
We used Python 3.14. `HistGradientBoosting` is not used because its compiled module was blocked on our machine;
`GradientBoosting` is used instead.

## Limitations

- **Survivorship bias:** the universe is today's S&P 500 members that joined before 2021, so past winners are over-represented.
- **Daily bars:** when the stop and the target fall on the same day, we assume the stop came first.
- **Simplified rules:** a fixed stop; the 3-day entry window is our own change.
- **One era:** 2021 – 2026 is mostly a bull market; costs are a flat 0.1% per round trip.
