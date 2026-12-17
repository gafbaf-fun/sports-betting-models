# Model Progress Log (NBA & NFL)

Public tracking log of model calibration, out-of-sample forecast accuracy, and forward line-evaluation results for both the **NBA** and **NFL** pipelines as they work toward verified profitability.

> **Tracking rules**
> - All forward ROI numbers in this log use **hypothetical flat 1-unit stakes** at archived pregame sportsbook quotes, completely separated from any personal real-money bet ledger.
> - No personal bankroll sizes, account balances, or wager amounts are recorded here.
> - Small live samples are explicitly labeled as **low sample / descriptive only**. Neither cross-validation scores nor simulated prop thresholds establish future profit.

---

## Current Status Snapshot (2026-12-17)

| Sport & Market | Stage | Go-Live Verdict | Headline Calibration / Accuracy | Forward Priced Sample |
| --- | --- | --- | --- | --- |
| **NBA — Team (ML / Spread)** | Active + Weekly Promotion Gate | **Forward testing** | CV Acc `67.3%`, Brier `0.2089`, ECE `0.0213`, Margin MAE `11.43` | `104` scored sides (`39` +EV, `8` official card) over 3 slates |
| **NBA — Player Props** | Active + Market Blend & Review Gate | **Forward testing** | CV MAE: PTS `4.64`, REB `1.91`, AST `1.36`, 3PM `0.90` | `1,704` scored sides (`357` +EV, `1` official card) over 3 slates |
| **NFL — Team (Phase 1)** | Signal A + Signal B + Weekly Retrain | **INFORMATIONAL-ONLY** | Walk-forward 2023–25 Signal B: Acc `67.9%`, Brier `0.2100`, Margin MAE `9.79` (Vegas `9.79`) | `15` live graded games (2026 Wk 14–15, low sample) |
| **NFL — Player Props (Phase 2)** | 6 Distributional Markets + Shadow Study | **CALIBRATED / INFORMATIONAL-ONLY** | All 6 markets beat EWMA MAE & Gaussian Brier/LogLoss; Mean ECE `0.0079–0.0220` | `807` live graded props (2026 Wk 14–15); `34` graded pairs in `receptions_v1` |

---

## NBA Model Progress

### 1. Active Model Benchmarks (Cross-Validation)
- **Database coverage:** `2,841` completed games (`2024-10-22` through `2026-12-16`) and `49,531` player game logs.
- **Active bundle trained:** `2026-12-14` (`2,737` training games, date-aligned feature pipeline, guarded by the 11-metric holdout promotion gate).

**Team Model (Winner & Margin Ensemble)**

| Metric | Active Bundle (2026-12-14) |
| --- | ---: |
| Winner CV Accuracy | `67.3%` |
| Winner CV Brier Score | `0.2089` |
| Winner CV Log Loss | `0.6058` |
| Winner CV ECE | `0.0213` |
| Margin CV MAE | `11.43 pts` |
| Margin CV RMSE | `14.56 pts` |

**Player Prop Models (Minutes + 4 Stat Markets)**

| Market | CV MAE | CV RMSE | Simulated O/U Brier |
| --- | ---: | ---: | ---: |
| Minutes (auxiliary) | `4.85 min` | — | — |
| Points | `4.64` | `6.05` | `0.2297` |
| Rebounds | `1.91` | `2.50` | `0.2197` |
| Assists | `1.36` | `1.85` | `0.2084` |
| 3-Pointers | `0.90` | `1.26` | `0.1809` |

### 2. Forward Opportunity Archive (Observed Sportsbook Quotes)
- **Window:** `2026-12-14` to `2026-12-16` (`3` slates; `1,856` archived rows, `1,808` graded, `48` DNP/void).
- **Note:** Only 3 slates have accumulated since the new forward opportunity archive and review policy launched; treat all ROI figures below as early descriptive diagnostics.

| Scope / Slice | Graded (`n`) | W–L | Actual Win % | Expected Win % | Model Brier | Market Brier | Flat 1u ROI |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **All scored sides** *(both sides of each market)* | 1,808 | 904–904 | `50.0%` | `50.0%` | `0.2418` | `0.2435` | `-6.8%` |
| **All positive EV (`EV > 0`)** *(includes review-held)* | 396 | 220–176 | `55.6%` | `56.0%` | `0.2409` | `0.2434` | `+3.7%` |
| ↳ +EV Moneyline *(low sample)* | 19 | 11–8 | `57.9%` | `61.4%` | `0.1901` | `0.2001` | `-2.3%` |
| ↳ +EV Spread *(low sample)* | 20 | 11–9 | `55.0%` | `59.7%` | `0.2441` | `0.2468` | `+4.0%` |
| ↳ +EV Player Props (all types) | 357 | 198–159 | `55.5%` | `55.5%` | `0.2434` | `0.2456` | `+4.0%` |
| &nbsp;&nbsp;&nbsp;↳ +EV Rebounds | 116 | 71–45 | `61.2%` | `55.3%` | `0.2351` | `0.2446` | `+14.4%` |
| &nbsp;&nbsp;&nbsp;↳ +EV Assists | 86 | 46–40 | `53.5%` | `54.8%` | `0.2372` | `0.2362` | `-0.3%` |
| &nbsp;&nbsp;&nbsp;↳ +EV Points | 155 | 81–74 | `52.3%` | `56.0%` | `0.2530` | `0.2515` | `-1.3%` |
| **Official saved card** *(very low sample: 3 slates)* | 9 | 3–6 | `33.3%` | `61.7%` | `0.2995` | `0.2606` | `-32.4%` |

### 3. NBA Next Milestones Toward Profitability
- [ ] Accumulate at least `100+` graded official-card picks and `1,000+` graded clean (non-review) +EV prop forecasts across diverse slates.
- [ ] Audit calibration by EV bucket (`5–10%`, `10–15%`, `15%+`) to diagnose why high-EV official card picks over-predicted win probability (`61.7%` expected vs. `33.3%` actual on the first 9 picks) and calibrate market-blend weights empirically.
- [ ] Track closing-line value (CLV) on NBA team spreads/moneylines and main prop lines.
- [ ] Verify weekly holdout promotion gate behavior across multiple consecutive Monday retrains (`data/models_backups/latest_evaluation.json`).

---

## NFL Model Progress

### 1. Phase 1 — Team Markets (Moneyline, Spread, Total)
- **Database coverage:** `1,901` completed NFL games (`2020–2026`) via nflverse, `519` pregame game-odds snapshots, and `43,921` prop snapshots.
- **Architecture:** **Signal A** (independent point-in-time ensemble) + **Signal B** (market-anchored residual model with key-number spread pricing).

#### Expanding Walk-Forward Backtest (2023–2025 Combined, `n = 855` games; 2026 Partial Holdout, `n = 193` games)

| Sample | Model | Winner Acc | Brier | Log Loss | ECE | Margin MAE | Vegas Margin MAE | Total MAE | Vegas Total MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2023–2025` | Vegas close | `67.9%` | `0.2100` | `0.6071` | `0.0359` | `9.79` | `9.79` | `10.12` | `10.12` |
| `2023–2025` | Signal A | `66.3%` | `0.2189` | `0.6272` | `0.0323` | `10.06` | `9.79` | `10.35` | `10.12` |
| `2023–2025` | Signal B | `67.9%` | `0.2100` | `0.6071` | `0.0359` | `9.79` | `9.79` | `10.13` | `10.12` |
| `2023–2025` | Consensus | `67.9%` | `0.2119` | `0.6116` | `0.0347` | `9.86` | `9.79` | `10.18` | `10.12` |
| `2026` *(partial)* | Vegas close | `67.2%` | `0.2119` | `0.6124` | `0.0469` | `9.32` | `9.32` | `10.52` | `10.52` |
| `2026` *(partial)* | Signal A | `66.1%` | `0.2115` | `0.6083` | `0.0593` | `9.44` | `9.32` | `11.21` | `10.52` |
| `2026` *(partial)* | Signal B | `67.2%` | `0.2119` | `0.6124` | `0.0469` | `9.29` | `9.32` | `10.54` | `10.52` |
| `2026` *(partial)* | Consensus | `67.2%` | `0.2090` | `0.6045` | `0.0341` | `9.32` | `9.32` | `10.78` | `10.52` |

#### Phase 1 Go-Live Gate Status

| Market | Signal B ECE | Brier Skill vs. Close | Log-Loss Skill vs. Close | Nested OOF Consensus | Verdict |
| --- | ---: | ---: | ---: | --- | --- |
| Moneyline | `0.036` *(limit ≤ 0.030)* | `0.0000` | `0.0000` | `0-0-0` *(shrunk to close)* | **INFORMATIONAL-ONLY** |
| Spread | `0.008` | `-0.0003` | `-0.0002` | `0-0-0` | **INFORMATIONAL-ONLY** |
| Total | `0.025` | `-0.0016` | `-0.0008` | `1-2-0` (`-34.9%` ROI) | **INFORMATIONAL-ONLY** |

- **Broader 2021–2026 walk-forward diagnostic (`n = 1,618` games):** Winner accuracy `66.5%` (Brier `0.2132`), Margin MAE `10.03` vs. market `9.71`, Total MAE `10.70` vs. market `10.34`. Raw ATS `785–793–40` (`49.7%`), rising to `52.7%` (`231–207–10`) at ≥3.0-point disagreement and `53.8%` (`57–49–2`) at ≥5.0-point disagreement; O/U `788–817–13` (`49.1%`).
- **Live forward tracking (2026 Weeks 14–15, `n = 15` graded games — low sample):** Winner accuracy `66.7%` (Brier `0.1720`), Margin MAE `10.57` vs. market `10.67` (model closer than market in `60.0%` of games), Total MAE `13.17` vs. market `12.23`, ATS `9–6–0`, O/U `6–9–0`.

### 2. Phase 2 — Distributional Player Props

#### Expanding Walk-Forward Backtest (2022–2026, Point-in-Time Features)

| Market (Distribution) | Rows (`n`) | Model MAE | EWMA MAE | Model Brier | Gauss Brier | Mean Thr ECE | Max Thr ECE | Real Settled Bets | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Passing Yards (`student_t_pos`) | 2,608 | `58.10` | `63.22` | `0.1921` | `0.2046` | `0.0220` | `0.0263` | 0 | **CALIBRATED / INFO-ONLY** |
| Rushing Yards (`hurdle_gamma`) | 10,650 | `16.88` | `17.57` | `0.0978` | `0.1078` | `0.0144` | `0.0227` | 0 | **CALIBRATED / INFO-ONLY** |
| Receiving Yards (`hurdle_gamma`) | 23,381 | `17.37` | `18.18` | `0.0981` | `0.1089` | `0.0081` | `0.0118` | 0 | **CALIBRATED / INFO-ONLY** |
| Receptions (`negbin`) | 23,381 | `1.34` | `1.38` | `0.1038` | `0.1117` | `0.0079` | `0.0194` | 0 | **CALIBRATED / INFO-ONLY** |
| Anytime TD (`binary_td`) | 27,701 | `0.275` | `0.282` | `0.1396` | `0.1514` | `0.0144` | `0.0144` | 0 | **CALIBRATED / INFO-ONLY** |
| Passing TDs (`negbin`) | 2,608 | `0.876` | `0.933` | `0.1769` | `0.1908` | `0.0218` | `0.0268` | 0 | **CALIBRATED / INFO-ONLY** |

All six prop markets pass the calibration and baseline-dominance criteria (`Mean ECE ≤ 0.030`, `Max ECE ≤ 0.045`, beating trailing EWMA MAE and Naive Gaussian Brier/LogLoss). They remain **informational-only** until at least `30` decided bets across `≥30` games are settled against real closing sportsbook prices with positive ROI and $p < 0.05$.

#### Live Forward Prop Grading (2026 Weeks 14–15, `n = 807` graded, `101` ungradeable excluded)

| Prop Market | Graded (`n`) | Live MAE | Live RMSE | Over Brier | Model Closer Than Line |
| --- | ---: | ---: | ---: | ---: | ---: |
| Anytime TD | 325 | — | — | `0.1375` | — |
| Receiving Yards | 172 | `19.10` | `25.99` | `0.2637` | `44.2%` |
| Receptions | 172 | `1.47` | `1.88` | `0.2664` | `48.3%` |
| Rushing Yards | 82 | `20.34` | `27.38` | `0.2929` | `41.5%` |
| Passing Yards | 28 | `52.90` | `68.11` | `0.2463` | `53.6%` |
| Passing TDs | 28 | `1.07` | `1.42` | `0.2350` | `67.9%` |

### 3. NFL Calibration Experiments & Prospective Shadow Study (`receptions_v1`)
- **Offline bias & dispersion audit (2026-12-11, see [docs/NFL_CALIBRATION.md](docs/NFL_CALIBRATION.md)):**
  - Team ridge bias adjustments for home favorites, rest advantage, and late-season totals did **not** beat the baseline (95% CIs crossed zero) — **rejected**.
  - High-usage prop dispersion multipliers did **not** pass for rushing yards or receiving yards — **rejected**.
  - High-usage receptions dispersion (`1.5×` negative-binomial size for players with ≥6 EWMA targets) showed a borderline offline Brier improvement (`-0.000215`) sensitive to bootstrap resampling — **kept out of production** and deployed in a prospective shadow study (`receptions_v1`).
- **Prospective `receptions_v1` status (as of 2026-12-17):**
  - `1,960` paired pregame snapshots captured across 2026 Weeks 14–15 (`34` graded primary high-usage observations across `1` completed week so far).
  - Interim descriptive score (primary `n = 34`): base count loss `2.2775` vs. shadow `2.2640`; simulated 1u ROI `-10.5%` (base, `12–13`) vs. `-10.7%` (shadow, `13–14`).
  - Decision gate remains locked until `≥500` graded changed forecasts across `≥12` season-weeks (scheduled review after 2027 Week 18 / February 2028 UTC).

### 4. NFL Next Milestones Toward Profitability
- [ ] Build a clean pre-close CLV archive across opening, mid-week, and pre-kickoff snapshots (closing lines are highly efficient; realistic NFL edge requires beating mid-week/opening prices and proving positive CLV).
- [ ] Settle `≥30` real two-sided priced prop observations per market to test whether calibrated distributional forecasts translate into positive real-price ROI.
- [ ] Improve Signal A / Signal B independent edge against closing numbers (target positive Brier and log-loss skill vs. the de-vigged close, not just parity).
- [ ] Continue running `receptions_v1` cleanly without peeking-based early stopping.

---

## Changelog

### 2026-12-17 — Initial Public Baseline (NBA + NFL)
- Published initial repository documentation ([README.md](README.md)) and unified NBA/NFL progress log.
- **NBA:** Added market-blended prop review policy, forward opportunity archive (`1,808` graded rows across `2026-12-14` to `2026-12-16`), and 11-metric holdout promotion gate for weekly retraining.
- **NFL:** Completed Phase 1 (team Signal A/B) and Phase 2 (6 distributional prop markets) walk-forward backtests; deployed automated pregame odds/prop capture (`519` game snapshots, `43,921` prop snapshots), weekly guarded retraining, and the `receptions_v1` paired shadow study (`1,960` snapshots, `34` graded primary rows).

<!--
### YYYY-MM-DD — Weekly Progress Update Template
- **NBA:** Active bundle date, CV metrics, cumulative forward +EV & official-card record (W–L, Brier vs. market, flat 1u ROI), promotion gate decisions.
- **NFL:** Cumulative live team & prop record, CLV summary, `receptions_v1` graded count, go-live gate status changes.
- **Engineering / Modeling Changes:** Key features, bug fixes, or experiments adopted/rejected.
-->
