"""Keep the offline experiment tied to pregame features and earlier seasons."""
import unittest
from unittest.mock import patch

import pandas as pd

from scripts import export_nfl_prop_folds as export


class PropFoldTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame([
            dict(season=year, week=1, game_id=str(year), player_id="a",
                 targets_ewma8=7., carries_ewma8=13., elig_receiving=1, elig_rushing=1,
                 **{export.PROP_TARGET_COLUMNS[key]: 4.0 for key in export.USAGE})
            for year in (2022, 2020, 2021)
        ])

    def test_held_out_season_never_used_for_fitting(self):
        with patch.object(export, "NFLPropModelTrainer") as trainer, \
                patch.object(export, "_batch_dist_specs", return_value=[{"mu": 4., "p_pos": .8, "mu_pos": 5., "shape_k": 2.}]):
            trainer.return_value.bundles = {key: {"feature_columns": ["week"]} for key in export.USAGE}
            folds = list(export.forecast_folds(self.data))
        calls = trainer.return_value._fit_prop.call_args_list
        self.assertEqual(len(calls), 6)
        self.assertEqual(len(folds), 6)
        for fold, call in zip(folds, calls):
            train, market = call.args
            season = fold.season.item()
            self.assertEqual(set(train.season), set(range(2020, season)))
            self.assertEqual(fold.market.item(), market)
            self.assertEqual(fold.usage.item(), 13 if market == "Rushing Yards" else 7)
            self.assertEqual(fold.y.item(), 4)

    def test_duplicate_player_games_rejected(self):
        with patch.object(export, "NFLPropModelTrainer") as trainer, \
                patch.object(export, "_batch_dist_specs", return_value=[]):
            trainer.return_value.bundles = {key: {"feature_columns": ["week"]} for key in export.USAGE}
            with self.assertRaisesRegex(ValueError, "duplicate"):
                list(export.forecast_folds(pd.concat([self.data, self.data])))

    def test_missing_or_incomplete_distribution_rejected(self):
        for spec in (None, {"p_pos": 0.9, "mu_pos": 5.}):
            with patch.object(export, "NFLPropModelTrainer") as trainer, \
                    patch.object(export, "_batch_dist_specs", return_value=[spec]):
                trainer.return_value.bundles = {key: {"feature_columns": ["week"]} for key in export.USAGE}
                with self.assertRaisesRegex(ValueError, "distribution"):
                    next(export.forecast_folds(self.data))
