"""Recreate out-of-season distribution parameters for offline calibration tests.

Run from the project root with python3 -m scripts.export_nfl_prop_folds.
No trained model is loaded or saved. The NFL database is read-only.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from model.nfl.prop_backtest import _batch_dist_specs
from model.nfl.prop_feature_store import PROP_TARGET_COLUMNS, build_nfl_prop_training_dataset
from model.nfl.prop_trainer import NFLPropModelTrainer, population_mask


USAGE = {"Rushing Yards": "carries_ewma8", "Receiving Yards": "targets_ewma8",
         "Receptions": "targets_ewma8"}
PARAMETERS = ["mu", "r", "p_pos", "mu_pos", "shape_k"]


def forecast_folds(frame):
    """Fit each market once per year using exclusively earlier seasons."""
    seasons = sorted(frame["season"].unique())
    for season in seasons[1:]:
        train = frame.loc[frame.season < season].reset_index(drop=True)
        test = frame.loc[frame.season == season].reset_index(drop=True)
        trainer = NFLPropModelTrainer(verbose=False)
        for market, usage in USAGE.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                trainer._fit_prop(train, market)
            bundle = trainer.bundles[market]
            if not bundle:
                raise ValueError(f"Insufficient training data for {market} in {season}")
            sub = test.loc[population_mask(test, market)].reset_index(drop=True)
            specs = _batch_dist_specs(bundle, sub, bundle["feature_columns"])
            keys = sub[["season", "week", "game_id", "player_id"]].copy()
            keys["market"] = market
            keys["usage"] = sub[usage]
            keys["y"] = sub[PROP_TARGET_COLUMNS[market]]
            if keys.isna().any().any() or keys.duplicated(["game_id", "player_id"]).any():
                raise ValueError(f"Missing or duplicate player-game for {market} in {season}")
            required = ["mu"] if market == "Receptions" else ["p_pos", "mu_pos", "shape_k"]
            if len(specs) != len(keys) or any(spec is None for spec in specs):
                raise ValueError(f"Missing distribution for {market} in {season}")
            params = pd.DataFrame(specs).reindex(columns=PARAMETERS)
            if not np.isfinite(params[required].to_numpy(float)).all():
                raise ValueError(f"Invalid distribution for {market} in {season}")
            yield pd.concat([keys, params], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv" or args.output.exists():
        parser.error("--output must be a new .csv file")
    frame = build_nfl_prop_training_dataset(args.db)
    folds = []
    for fold in forecast_folds(frame):
        print(f"{fold.season.iloc[0]} {fold.market.iloc[0]} {len(fold)}", flush=True)
        folds.append(fold)
    pd.concat(folds, ignore_index=True).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
