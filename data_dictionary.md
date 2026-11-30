# Data dictionary — trades dataset

Prices are split- and dividend-adjusted (Yahoo, auto_adjust=True). EMA20 uses adjust=False; ATR14 is a 14-day simple average of true range.
Columns in the 'outcome' group must NEVER be used as features.

| column | group | meaning | known when |
|---|---|---|---|
| `ticker` | id | Stock ticker (Yahoo format) | - |
| `signal_date` | id | Date of the signal (touch) bar | signal close |
| `direction` | id | long or short | signal close |
| `event` | id | signal or gap_through | signal close |
| `sector` | id | GICS sector | - |
| `cap_bucket` | id | large (all S&P 500 members) | - |
| `streak_start_date` | id | First gap bar of the streak | signal close |
| `extreme_date` | id | Bar with the streak's extreme (target) | signal close |
| `planned_entry` | level | Signal high + $0.01 (long) / low - $0.01 (short) | signal close |
| `stop` | level | Signal low - $0.01 (long) / high + $0.01 (short) | signal close |
| `target` | level | Streak's highest high (long) / lowest low (short) | signal close |
| `status` | outcome | filled / unfilled / unresolved / gap_through | after entry day |
| `entry_date` | outcome | Day the entry order filled | entry day |
| `fill_price` | outcome | Actual fill: worse of stop price and open | entry day |
| `exit_date` | outcome | Day the trade closed | exit |
| `exit_price` | outcome | Actual exit price | exit |
| `exit_reason` | outcome | target / stop / time / same_bar | exit |
| `holding_days` | outcome | Trading days from entry to exit | exit |
| `return_pct` | outcome | Gross return of the trade (direction-adjusted) | exit |
| `return_net` | outcome | return_pct minus round-trip cost | exit |
| `r_multiple` | outcome | Profit or loss divided by risk per share | exit |
| `mfe_pct_of_target` | outcome | Max favourable move as % of distance to target | exit |
| `label` | outcome | 1 if return_net > 0, else 0 (ML target) | exit |
| `streak_len` | feature | Number of consecutive gap bars | signal close |
| `max_dist_atr` | feature | Furthest the streak got from the EMA, in ATRs | signal close |
| `ema_slope_atr` | feature | EMA change over 5 days in ATRs (direction-adjusted) | signal close |
| `streak_return` | feature | Return over the streak (direction-adjusted) | signal close |
| `recent_range_atr` | feature | Average range of the last 5 gap bars, in ATRs | signal close |
| `n_big_trend_bars` | feature | Last 5 gap bars with body >= 0.6 ATR in trend direction | signal close |
| `n_gaps_in_streak` | feature | Price gaps between bars during the streak | signal close |
| `pullback_depth_atr` | feature | Extreme to signal-bar low (long) / high (short), in ATRs | signal close |
| `bars_since_extreme` | feature | Bars between the extreme and the signal bar | signal close |
| `body_ratio` | feature | Signal bar body / range | signal close |
| `close_position` | feature | Where the signal bar closed in its range (1 = best for trade) | signal close |
| `tail_with` | feature | Tail in favour of the trade / range | signal close |
| `tail_against` | feature | Tail against the trade / range | signal close |
| `signal_range_atr` | feature | Signal bar range in ATRs | signal close |
| `signal_with_trade` | feature | 1 if the signal bar closed in the trade direction | signal close |
| `signal_gap_atr` | feature | Signal bar open vs previous close, in ATRs (direction-adjusted) | signal close |
| `planned_rr` | feature | Planned reward / risk from planned levels | signal close |
| `risk_atr` | feature | Planned risk in ATRs | signal close |
| `reward_atr` | feature | Planned reward in ATRs | signal close |
| `atr_pct` | feature | ATR14 / close (volatility in %) | signal close |
| `volume_ratio` | feature | Signal-day volume / average of previous 20 days | signal close |
| `spy_above_ema50` | feature | 1 if SPY closed above its 50-day EMA | signal close |
| `spy_ret_20d` | feature | SPY return over the last 20 trading days | signal close |
| `vix_level` | feature | VIX close | signal close |
| `spy_trend_with_trade` | feature | 1 if the SPY trend agrees with the trade direction | signal close |
| `spy_ret_20d_dir` | feature | spy_ret_20d, direction-adjusted | signal close |
