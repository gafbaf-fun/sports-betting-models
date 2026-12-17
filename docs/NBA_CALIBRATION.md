# NBA card and forecast evaluation

## Reading the card

Open **Top +EV Card**. Set the total number of picks, maximum player props and maximum team bets. A zero maximum disables that market. The default is one prop and up to eight team bets, subject to the overall pick limit. The card may return fewer picks or pass. It never reserves a slot for a prop.

**Include parlay** starts off. Turning it off preserves the entered amount for next time and allocates no money to a parlay. A single qualifying bet cannot form a parlay. The 3 PM Eastern task uses these NBA limits and parlay controls and keeps its own $35 budget, three-pick maximum, 5% EV floor and whole-dollar sizing. NFL preferences are stored separately.

Expand **Team and player rankings** to compare prices and review exclusions. For a prop with both sides priced, divide each side’s implied probability by the sum of both implied probabilities. Average the resulting no-vig probability with the model probability. At decimal odds D and adjusted probability p, estimated EV per dollar is p × D − 1. A 20 percentage point or larger gap between the raw model and no-vig probability requires review. This threshold and the equal weights are provisional choices. They have not been optimized on historical sportsbook prices.

The card and Player Props page hold lines for review when a fair two-sided price is missing, projected minutes are below 20, or the player is returning from an absence. When a projection is unavailable, the model can use season minutes. New forecasts without either estimate require review. Older saved lines without minutes fields show a warning. A clean alternate can qualify even if the main line needs review.

## Checking results

The **Performance** page separates graded forecasts from the real bet ledger. The forecast table uses a hypothetical one-unit stake at the archived price. Wagers, account balance and real profit only come from the ledger.

- Start with **Official saved card** to check the decisions the ranking system actually made.
- Compare **All positive EV** with the selected picks, then filter by prop type. This includes estimates held for review.
- **All scored sides** includes opposing sides of the same market. A win rate near 50% across both sides is expected and says little about the top picks.
- Compare predicted and observed win rates within probability and EV ranges. A lower Brier score means smaller squared probability errors. Read the sample counts alongside the rates. Markets from the same game can be correlated.

The archive preserves snapshots in the NBA SQLite database. The official card preserves the scheduled price. Selected and unpicked filters use the latest card decision even after you open the detail pages. Other filters use the latest snapshot of a given game, selection, side and line. Price changes do not create independent observations. The morning job syncs results before grading. To grade forecasts from an already synced cache without touching the ledger, run the following from the project root.

```sh
/usr/bin/python3 model/daily_card.py --settle-opportunities --no-card
```

Historical training scores on simulated prop lines and these forward results on actual quoted prices answer different questions. Neither establishes future profit.

## Weekly model evaluation

The Monday job syncs ESPN and runs `/usr/bin/python3 model/train_models.py --cached`. It reserves at least one new game date for training, then holds out the shortest block of recent whole dates with at least 10 games and 10 player rows per stat. With too little new data, the active models stay in place.

The challenger must improve at least one of 11 measures without worsening any of them. These are winner Brier score, margin MAE and RMSE, and MAE and RMSE for each of the four player stats. Both models predict the same games and player rows. This checks forecast quality. It does not test profit at sportsbook prices.

After a pass, the job backs up the active files and refits on the full history, including the holdout, with the chosen parameters. It reloads the staged models and checks predictions before publishing. The holdout scores describe the challenger before that final refit. Check `data/models_backups/latest_evaluation.json` for the outcome and evaluation dates.
