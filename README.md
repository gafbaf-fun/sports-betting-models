# Sports Betting Models (NBA & NFL)

Quantitative forecasting, probability calibration, and line-evaluation pipelines for **NBA** and **NFL** team markets and player props, paired with a Streamlit dashboard and automated evaluation gates.

This repository is published to track model engineering, calibration experiments, and forward performance openly as both models work toward verified, out-of-sample profitability. See [PROGRESS.md](PROGRESS.md) for the live benchmark and milestone log.

> **Evaluation policy:** Models remain **informational-only** until they pass out-of-sample calibration and real-price profitability gates. Historical backtests on synthetic or closing lines measure forecast quality and do not establish future betting profit.

---

## Highlights

### NBA Pipeline (`model/`, `main.py`, `dashboard/`)
- **Date-aligned team ensemble:** Blended winner and point-margin models trained strictly on pre-game point-in-time features (rolling efficiency, Elo, schedule/rest, opponent adjustments).
- **Player prop projections:** Minutes projection plus per-stat XGBoost models for **Points, Rebounds, Assists, and 3-Pointers**.
- **Market-blended review policy:** Averages raw model probabilities with no-vig two-sided sportsbook probabilities and holds lines for review when minutes are low, a player is returning from absence, two-sided pricing is missing, or model-vs-market divergence exceeds 20 percentage points (see [docs/NBA_CALIBRATION.md](docs/NBA_CALIBRATION.md)).
- **Forward opportunity archive:** Archives scored slates and grades hypothetical 1-unit returns at observed quotes separately from any personal bet ledger.
- **Guarded weekly retraining:** Challenger models must improve at least one of 11 holdout metrics (winner Brier, margin MAE/RMSE, and stat MAE/RMSE across all four prop markets) without regressing any of them before replacing the incumbent bundle.

### NFL Pipeline (`model/nfl/`)
- **Phase 1 — Team markets (Moneyline, Spread, Total):**
  - **Signal A:** Independent point-in-time ensemble built from nflverse play-by-play, EPA, QB, rest, weather, and injury data.
  - **Signal B:** Market-anchored residual model with key-number-aware spread pricing (`3`, `7`, `6`, `10`, `14`) and push-aware EV calculations.
  - **Go-live gate:** Requires calibrated ECE ($\le 0.03$), positive Brier/log-loss skill vs. the de-vigged close, and statistically significant nested out-of-sample ROI before leaving informational-only status.
- **Phase 2 — Distributional player props:** Expanding walk-forward distributional models for **Passing Yards** (`student_t_pos`), **Rushing Yards** & **Receiving Yards** (`hurdle_gamma`), **Receptions** & **Passing TDs** (`negbin`), and **Anytime TD** (`binary_td`).
- **Pregame odds & CLV tracking:** Captures pre-kickoff game odds and player prop snapshots without using paid Odds API credits by default.
- **Prospective calibration studies:** Paired shadow evaluation (`receptions_v1`) comparing production forecasts against high-usage dispersion adjustments on frozen pregame quotes (see [docs/NFL_CALIBRATION.md](docs/NFL_CALIBRATION.md)).

### Dashboard (`dashboard/`)
- Multi-page Streamlit interface covering **Top +EV Card**, **Team Bets**, **Player Props**, **Performance / Model Accuracy**, **My Bets**, and **AI Analyst** across both NBA and NFL.

---

## Repository Structure

```text
.
├── main.py                      # NBA orchestration (sync, guarded retrain, live scoring)
├── config.py                    # Core NBA configuration and environment variable bindings
├── requirements.txt             # Python dependencies
├── .env.example                 # Template for optional local API keys
├── PROGRESS.md                  # Public NBA & NFL performance and milestone log
├── model/
│   ├── train_models.py          # NBA training & 11-metric holdout promotion gate
│   ├── nba_promotion_gate.py    # Holdout split and incumbent-vs-challenger evaluator
│   ├── nba_publish.py           # Atomic staged publishing and backup retention
│   ├── daily_card.py            # NBA daily card generation and opportunity grading
│   ├── nba_opportunities.py     # Forward forecast archive and calibration reporting
│   ├── prop_review.py           # Blended probability and minutes/absence review gates
│   ├── espn_sync.py             # Free ESPN NBA box scores, schedules, odds, and injuries
│   └── nfl/                     # NFL Phase 1 (team) & Phase 2 (props) pipeline
│       ├── data_sync.py         # nflverse + ESPN NFL data ingestion
│       ├── feature_store.py     # Point-in-time NFL team features
│       ├── prop_feature_store.py# Point-in-time NFL player prop features
│       ├── model_trainer.py     # Signal A & Signal B team models
│       ├── prop_trainer.py      # Distributional player prop models
│       ├── backtest.py          # Expanding walk-forward team backtest & go-live gate
│       ├── prop_backtest.py     # Expanding walk-forward prop backtest
│       ├── clv_tracker.py       # Pregame odds/prop snapshots & CLV grading
│       ├── accuracy.py          # NFL accuracy summary and factor diagnostics
│       ├── reception_study.py   # Prospective paired receptions dispersion study
│       └── retrain.py           # Guarded weekly NFL retraining pipeline
├── dashboard/                   # Streamlit UI (NBA + NFL views)
├── docs/
│   ├── NBA_CALIBRATION.md       # NBA card rules, grading, and weekly evaluation spec
│   ├── NFL_CALIBRATION.md       # NFL calibration experiments and prospective study plan
│   └── PUBLIC_DASHBOARD_PLAN.md # Hosted read-only dashboard deployment notes
├── scripts/                     # Utility scripts (offline fold export, snapshot helpers)
└── tests/                       # Offline unit test suite (57 test modules)
```

Local runtime state—SQLite databases (`data/betting_model.db`, `data/nfl_model.db`), trained model binaries (`data/models/`), logs, and any personal bet ledger—is excluded via `.gitignore` and never committed.

---

## Quickstart

### 1. Install dependencies
Python 3.11+ is recommended (the core offline pipeline and tests also run on Python 3.9+).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure optional environment variables
Copy `.env.example` to `.env` if you want to enable optional external integrations:

```bash
cp .env.example .env
```

Free ESPN feeds (NBA box scores, injuries, DraftKings odds/props) and nflverse releases (NFL play-by-play, schedules, player stats, rosters) work with no API keys. Optional keys supported via `.env`:
- `ODDS_API_KEY` — optional fallback/multi-book odds via The Odds API
- `BALLDONTLIE_API_KEY` — optional NBA stats fallback
- `PROPLINE_API_KEY` — optional DraftKings receptions quotes for the NFL `receptions_v1` study
- `GEMINI_API_KEY` / `ANALYST_API_KEY` / `OPENAI_COMPAT_API_KEY` — optional AI analyst summaries

### 3. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

---

## Common Commands

### NBA
```bash
# Sync NBA box scores and schedules from ESPN
python3 model/espn_sync.py

# Train / evaluate NBA models via the holdout promotion gate
python3 model/train_models.py --cached

# Score today's NBA card and archive forward opportunities
python3 model/daily_card.py

# Grade settled forward NBA opportunities without building a new card
python3 model/daily_card.py --settle-opportunities --no-card
```

### NFL
```bash
# Sync nflverse data and ESPN NFL feeds
python3 -m model.nfl.data_sync

# Run guarded NFL weekly retrain & accuracy summary refresh
python3 -m model.nfl.retrain

# Run expanding walk-forward backtests
python3 -m model.nfl.backtest
python3 -m model.nfl.prop_backtest --write-report

# Capture pregame NFL odds, props, and paired receptions study snapshots
python3 -m model.nfl.clv_tracker --capture --with-props
```

### Tests
```bash
python3 -m unittest discover -s tests
```

---

## Documentation
- **[PROGRESS.md](PROGRESS.md)** — Running NBA & NFL benchmark numbers, calibration status, and changelog toward profitability.
- **[docs/NBA_CALIBRATION.md](docs/NBA_CALIBRATION.md)** — NBA card controls, market-blended EV formula, review flags, and 11-metric weekly promotion gate.
- **[docs/NFL_CALIBRATION.md](docs/NFL_CALIBRATION.md)** — NFL offline calibration audits and the prospective `receptions_v1` study design.
- **[docs/PUBLIC_DASHBOARD_PLAN.md](docs/PUBLIC_DASHBOARD_PLAN.md)** — Notes on hosting a read-only public Streamlit deployment.
