# Public dashboard plan

Publish the Streamlit app so friends can browse tonight's card without touching personal bets or API keys. Local development stays on OpenCode + free DeepSeek (`ANALYST_PROVIDER=opencode_cli`, $0). The hosted app switches to an OpenAI-compatible free model and a shared cache.

## 1. Host on Streamlit Community Cloud

- Public GitHub repo, Python 3.11+.
- Community Cloud app entrypoint: `dashboard/app.py`. Dependencies come from `requirements.txt`.
- Put every secret in the app's **Secrets** (TOML), not in the repo:

```toml
PUBLIC_MODE = "true"
ADMIN_PIN = "choose-a-long-pin"
ANALYST_PROVIDER = "openai_compat"
ANALYST_BASE_URL = "https://openrouter.ai/api/v1"
ANALYST_MODEL = "deepseek/deepseek-chat:free"
ANALYST_API_KEY = "openrouter-key"
ODDS_API_KEY = "odds-api-key"
```

`model/ai_analyst.py` reads `ANALYST_PROVIDER` from `config` when that attribute exists, otherwise from the environment. Streamlit secrets loaded into the environment at startup are enough; `config.py` does not have to grow a new constant before the first deploy.

## 2. What friends can see

`PUBLIC_MODE=true` is the public app. `ADMIN_PIN` is required before any write to **My Bets**.

| Surface | Public |
| --- | --- |
| Daily Top 3 Card | View |
| Team Bets | View |
| Player Props | View |
| Performance | View (model record, not the personal ledger) |
| AI Analyst | View, served from a shared cache |
| My Bets | Read-only until the PIN is entered; only then can someone add or grade a personal bet |

The personal ledger stays in `data/bet_tracker.json` on the machine that owns it. Do not point the public app at that file.

## 3. Free cloud analyst

Hosted provider: `openai_compat` against OpenRouter's free DeepSeek (`deepseek/deepseek-chat:free` or the current `:free` DeepSeek id). That path has no Google Search.

Give the model live injury context instead:

- Fetch the ESPN (or BallDontLie) injury list on the server.
- Pass it as `injuries_by_team` into `scout_matchup(...)` and `generate_slate_briefing(...)`. The analyst formats player, status, detail, and comment into the prompt.
- Wrap those calls in `@st.cache_data(ttl=1800)` keyed by slate date, matchup, and injury snapshot so every visitor in a 30-minute window shares one completion.

`get_analyst_status()` is what the tab should display: provider, model, whether it is configured, and `supports_search` (true only for `gemini`).

Local override, unchanged: leave `ANALYST_PROVIDER` unset (or set `opencode_cli`) and use `~/.opencode/bin/opencode` with `opencode/deepseek-v4.1-flash-free`.

## 4. Keep cloud stats fresh with GitHub Actions

Streamlit Cloud deploys the git tree. `data/` is gitignored today, so a cron that only writes the runner's disk does not update the app. The workflow should commit the generated database and model files the dashboard reads, and should not commit `data/bet_tracker.json`.

Suggested schedule:

- **Daily** (morning, before tipoff): `model/espn_sync.py` for the current season, then `model/daily_card.py` to rebuild the Daily Top 3 artifact the public tab reads.
- **Weekly**: `model/train_models.py --cached` so winner, margin, and prop models stay aligned with the synced box scores.

Sketch (`.github/workflows/refresh-card.yml`):

```yaml
name: refresh-card
on:
  schedule:
    - cron: "0 15 * * *"   # 15:00 UTC, daily
    - cron: "0 16 * * 1"   # Mondays, train after the daily sync
  workflow_dispatch:
jobs:
  refresh:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: python model/espn_sync.py
      - run: python model/daily_card.py
      - name: Retrain weekly
        if: github.event.schedule == '0 16 * * 1'
        run: python model/train_models.py --cached
      - name: Commit public artifacts
        run: |
          git add -f data/betting_model.db data/models data/daily_card.json
          git reset HEAD data/bet_tracker.json || true
          git diff --cached --quiet || git commit -m "Refresh public card and models"
          git push
```

`model/daily_card.py` is the card job this workflow expects. Add it (and a narrow gitignore exception for the public artifacts) before turning the cron on. Odds still need `ODDS_API_KEY` as an Actions secret if the card job calls The Odds API.

## 5. Security checklist

- `.env` is gitignored. Never commit it. Community Cloud secrets replace it.
- `data/bet_tracker.json` is personal. `data/` is gitignored; the refresh workflow must keep force-adding that file off the commit.
- `ADMIN_PIN`, `ODDS_API_KEY`, and `ANALYST_API_KEY` live only in Streamlit secrets and GitHub Actions secrets.
- Public mode does not expose key entry, raw `.env` dumps, or the bet ledger.
- Free-tier keys can still be revoked. Rotate them if a secret ever lands in a commit, a log, or a screenshot.
- The analyst prompt includes injuries and model numbers, not account credentials.
