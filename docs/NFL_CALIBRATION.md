# NFL calibration experiments

Keep the current forecasts. Neither team correction met the adoption criteria. The receptions result was sensitive to bootstrap sampling. Scheduled jobs, model files and stake eligibility are unchanged.

## Evaluation design

The earlier accuracy report uses one synthetic line per market. For example, its rushing-yard analysis tests 24.5 yards. A player who clears 24.5 more often than forecast may still average fewer yards than forecast. Raising every projection would conflate two separate questions.

For rushing yards, receiving yards and receptions, evaluate the existing model across **every** threshold in `prop_backtest.THRESHOLDS`. Define high usage before kickoff using an eight-game exponentially weighted average of at least 12 carries for rushing or six targets for receiving. Keep the projected mean fixed. Change only the spread of outcomes for that group. A larger Gamma shape or negative binomial size makes outcomes more concentrated around the same mean.

The team experiment tested projected home favorites and a home rest advantage of at least two days for margins, and late regular-season games and playoff games for totals. The baseline audit describes the groups. The team results section evaluates the corrections.

For each season, fit the correction using only earlier seasons' out-of-season predictions and results. The first evaluation year, 2021, has no earlier predictions for fitting the correction, so both forecasts are identical. Report 2026 separately. It is an incomplete season and was already included in the exploratory report, so even a successful replay needs future confirmation.

## Decision rule

Use mean Brier score across thresholds for props and mean absolute error for team predictions. Lower is better for both. Compare on the same events, grouping all observations from the same NFL week together for the bootstrap. For props, average threshold scores within each player-game first. This avoids counting alternate lines as independent bets.

Consider a change for further validation only if its paired 95% interval for the primary error difference lies below zero, 2026 also improves, and the secondary measure (log loss for props or RMSE for teams) does not worsen. Check individual lines and seasons for concentrated regressions. Intervals describe each comparison separately. Multiple markets and prior exploration make positive findings provisional.

No historical prop prices are inferred. These checks measure forecast quality. They cannot establish betting profit or justify increasing a stake.

## Baseline audit

The December 11, 2026 database snapshot contained 1,618 graded team forecasts and 109,695 graded player props from backtests. Of these props, 69,723 were in scope for this experiment. Joining by game, player, season, week and market produced exactly one saved prediction and matching outcome for every exported row. The reconstructed means and probabilities at the saved line agreed within 1e-10.

| High-usage group | Player-games | Actual minus forecast mean | Over-rate error at lowest line | At highest line |
|---|---:|---:|---:|---:|
| Rushing yards | 2,177 | −0.902 yards | +5.30 pp | −2.19 pp |
| Receiving yards | 4,496 | +0.013 yards | +2.54 pp | −0.77 pp |
| Receptions | 4,496 | +0.022 catches | +3.14 pp | +0.15 pp |

Over-rate error is the percentage of players who cleared the threshold minus the average forecast probability, in percentage points. Yardage lines run from 24.5 to 99.5 and reception lines from 2.5 to 6.5.

The dashboard identifies home favorites using the market spread. Across those 977 games, home teams beat the predicted margin by 1.57 points on average. The model itself favored 960 home teams, whose average margin error was +0.67 points. The correction uses the latter definition because a closing spread may be unavailable at forecast time. Home teams with at least two extra rest days had an average margin error of +1.93 points across 193 games. In the regular season from week 13 onward, totals averaged 0.38 points below forecast across 477 games.

## Team results

Keep the current team forecasts. Each correction used ridge regression without an intercept (penalty 100), with at least 200 prior games and a two-point cap in either direction. The intervals below use 5,000 paired resamples of season-week groups. Positive changes in mean absolute error (MAE) indicate worse forecasts.

| Target | Current MAE | Adjusted MAE | Change in points (95% interval) | Partial 2026 change |
|---|---:|---:|---:|---:|
| Home margin | 10.0317 | 10.0426 | +0.0109 (−0.0092 to +0.0312) | +0.0502 |
| Game total | 10.6952 | 10.6900 | −0.0051 (−0.0263 to +0.0151) | −0.0035 |

Both intervals include zero. The margin point estimates were higher overall and in the 194 games from 2026, but neither difference was distinguishable from zero. For totals, the small MAE improvement came with worse overall root mean squared error (13.4284 to 13.4379). The study covers the 2021–2026 walkforward_v1 backtest only.

The 285 games from 2021 have identical forecasts by design. Across the remaining 1,333 games the MAE changes were +0.0132 for margin and −0.0062 for totals. Treat annual subgroup intervals as descriptive only. Playoffs span just four weeks per season and the 2026 late-season sample is incomplete. Week resampling does not account for shared model uncertainty across weeks of the same season.

## Prop results

Fit each multiplier using at least 250 earlier high-usage player-games, defaulting to 1 below that count. Choose from 0.75, 1, 1.25, 1.5, 2 and 3 by minimizing mean Brier score plus 0.0001 times the squared natural logarithm of the multiplier. Poisson forecasts remain unchanged.

The figures below cover high-usage players only. Other predictions are unchanged. Negative changes favor the adjustment. Intervals use 5,000 paired week resamples with seed 42. In the JSON, line bias is forecast minus actual, the opposite sign of the over-rate errors in the baseline table.

| Market | Brier change | 95% interval | Log loss change | Partial 2026 Brier change |
|---|---:|---:|---:|---:|
| Rushing yards | −0.000562 | −0.001358 to +0.000317 | +0.000490 | −0.001089 |
| Receiving yards | +0.000279 | −0.000217 to +0.000775 | +0.001587 | −0.000907 |
| Receptions | −0.000215 | −0.000431 to −0.000002 | −0.000395 | −0.000235 |

Receptions alone passed the initial screen. The selected multiplier was 1.5 for 2022 through 2026. A sensitivity check with 100,000 draws and seed 888 gave an interval of −0.00042917 to +0.00000015, which includes zero. Resampling by player instead of week gave −0.000460 to +0.000025. Neither check accounts for the uncertainty of choosing the multiplier. Both scores worsened slightly in 2025, and the partial 2026 Brier interval includes zero. The 2.5, 3.5 and 4.5 thresholds improved, while 5.5 and 6.5 worsened. Keep the 1.5 multiplier for prospective evaluation only. Compare it with unchanged forecasts on future games using recorded pregame prices before drawing conclusions about profit.

For rushing yards, log loss worsened and the Brier interval includes zero. For receiving yards, both scores worsened. The high-usage subset is the focus because it is the only group whose predictions change. The report also shows all rows. Both summaries include the unchanged 2021 season.

| Reception threshold | Brier change (95% interval) | Log loss change |
|---|---:|---:|
| 2.5 | −0.000544 (−0.000938 to −0.000164) | −0.001468 |
| 3.5 | −0.000577 (−0.001025 to −0.000147) | −0.001315 |
| 4.5 | −0.000267 (−0.000575 to +0.000042) | −0.000415 |
| 5.5 | +0.000176 (−0.000050 to +0.000409) | +0.000666 |
| 6.5 | +0.000138 (−0.000069 to +0.000357) | +0.000556 |

These exploratory intervals do not adjust for testing multiple thresholds. Selecting the lowest lines after seeing results would overstate the evidence. No stake change is supported.

## Reproduce the experiments

From the repository root, use an NFL database snapshot containing the historical features, outcomes and backfilled predictions. The export refits each season and can take several minutes.

```sh
work=$(mktemp -d)
python3 -m model.nfl.team_bias --db data/nfl_model.db --output "$work/team-results.json"
python3 -m scripts.export_nfl_prop_folds --db data/nfl_model.db --output "$work/folds.csv"
python3 -m model.nfl.prop_dispersion --input "$work/folds.csv" --output "$work/prop-results.json"
```

## Forward receptions study (receptions_v1)

Open **NFL → Model Accuracy → Receptions · forward comparison and manual prices**. This section queries SQLite independently of the weekly accuracy summary. It can take up to one minute to refresh. The production card, stake gates, ledger and retraining pipeline never consume the alternative predictions.

### Collection

The existing `model.nfl.clv_tracker --capture --with-props` jobs automatically capture paired forecasts. A live run makes one [PropLine league request](https://prop-line.com/docs) for NFL receptions if `PROPLINE_API_KEY` is configured in the ignored local environment. Neither replaying an injected slate nor opening the dashboard calls PropLine. The existing ESPN flow still runs. No paid Odds API credits are used for the study.

The first version uses DraftKings to avoid retrospectively choosing a sportsbook. PropLine events must be pregame, match both teams and the scheduled start, and resolve to exactly one roster player by ESPN ID. Only full-game, unsuspended, main two-sided lines qualify. Unmatched players and duplicate main lines are skipped. ESPN lines with estimated prices or inferred sides can inform forecast accuracy. Automatic profit estimates require a named book, two genuine prices, explicit over and under sides, and evidence that the quote was seen within 30 minutes before capture. These are historical observations. Price availability at execution is unverified.

The NFL database stores these records separately from actual bets.

- `nfl_reception_pairs` saves player and game identity, schedule, book, line, prices, quote provenance, capture and provider timestamps, pregame features, feature hash, artifact SHA-256, training eligibility, prior games, usage, distribution parameters and both models' over/under/push probabilities. A changed model file creates a distinct fingerprint. Each pair always uses one file. The alternative multiplies negative-binomial size by 1.5 at six or more EWMA targets, leaving mean and all other inputs fixed. Poisson and lower-usage rows are unchanged controls.
- `nfl_reception_capture_log` records inserts, duplicates and scoring rejections. The scheduler also reports PropLine event, matched and saved counts. Check these if coverage falls.
- `nfl_reception_manual` links self-reported quotes to their original frozen forecast. Select an upcoming player, enter the current main line and both American prices from one book, and save immediately. The server uses entry time and rejects stale forecast selections or closed games. There is no backdating. Manual quotes have their own report and cannot replace automatic observations.
- The existing morning results sync supplies `nfl_games` and `nfl_player_week_stats`. Each dashboard refresh joins by game, season, week, player and teams. Both final scores and participation evidence are required. A positive snap count or target confirms an active zero. Missing evidence remains unresolved and is rechecked on subsequent refreshes. Do not count an absent player as an under. Stat corrections change the derived results. Export the full JSON audit, including stat timestamps and snapshot selections, to preserve any particular review.

### Evaluation plan fixed before prospective outcomes

The primary population is training-eligible receivers with prior games and a changed dispersion. Use the last automatic pregame forecast per player-game, independent of the result, price availability and expected value. The primary score is negative log probability of the exact reception count. Lower is better. Secondary scores are three-outcome Brier (half the sum of squared errors across over, under and push), line log loss and signed over bias. The report also shows unchanged controls in the all-eligible view.

Use the last valid two-sided automatic quote per player-game for simulated returns, even if a later unpriced line exists. Each model separately selects its highest strictly positive expected net return, using unconditional win and loss probabilities. A pick risks one unit. A pass or push earns zero. ROI divides net units by units risked. The paired profit difference divides by all opportunities including passes. The audit includes no-vig market over probability conditional on no push and the book's overround. Source-specific and self-reported slices are exploratory. This policy tests historical decisions at observed quotes and does not model execution or establish profitability.

The review window runs from deployment through week 18 of the 2027 regular season, including intervening playoffs. Review once on or after February 1, 2028 UTC to allow results to settle. Interim values are descriptive. Require at least 500 graded changed forecasts across at least 12 season-weeks. Withhold intervals if unresolved outcomes exceed 5% of started observations or there are fewer than 12 weeks. Require both 95% intervals for alternative minus current exact-count loss to be below zero (5,000 paired resamples by season-week and separately by player), with no worsening in Brier or line log loss. The two cluster checks test sensitivity to dependence and are not a joint confidence guarantee. The result can only qualify the model for human review. There is no automatic promotion or stake change.
