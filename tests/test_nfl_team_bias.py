"""Offline tests for the team residual study."""
import unittest

import numpy as np
import pandas as pd

from model.nfl.team_bias import evaluate, paired_ci


def games(n=200):
    seasons = [2021] * n + [2022, 2023]
    return pd.DataFrame(dict(game_id=list(map(str, range(len(seasons)))), season=seasons,
                             week=13, game_type='REG', home_rest=9, away_rest=7,
                             pred_margin=2., actual_margin=6., pred_total=44.,
                             actual_total=40., source='backtest', model_version='walkforward_v1'))


class TeamBiasTest(unittest.TestCase):
    def test_threshold_joint_ridge_and_combined_cap(self):
        cold = evaluate(games(199))['years']['2022']
        for target in ('margin', 'total'):
            self.assertEqual(cold[target]['champion'], cold[target]['challenger'])
        fold = evaluate(games())['years']['2022']
        for weight in fold['margin']['weights'].values():
            self.assertAlmostEqual(weight, 1.6)
        self.assertAlmostEqual(fold['total']['weights']['late_regular'], -8 / 3)
        self.assertEqual(fold['total']['weights']['playoff'], 0)
        for target in ('margin', 'total'):
            self.assertAlmostEqual(fold[target]['mae_delta'], -2)

    def test_future_and_held_out_labels(self):
        rows = games()
        before = evaluate(rows)['years']
        rows.loc[rows.season == 2023, ['actual_margin', 'actual_total']] = [-8., 50.]
        after = evaluate(rows)['years']
        self.assertEqual(before['2022'], after['2022'])
        for target in ('margin', 'total'):
            self.assertEqual(before['2023'][target]['weights'], after['2023'][target]['weights'])
            self.assertNotEqual(before['2023'][target]['champion'], after['2023'][target]['champion'])

    def test_groups_and_market_independence(self):
        rows = games()
        rows.loc[200, ['week', 'game_type', 'pred_margin', 'home_rest']] = [19, 'WC', 0., 8]
        report = evaluate(rows)
        fold = report['years']['2022']
        self.assertEqual(fold['margin']['groups']['either']['n'], 0)
        self.assertEqual(fold['total']['groups']['late_regular']['n'], 0)
        self.assertEqual(fold['total']['groups']['playoff']['n'], 1)
        self.assertEqual(fold['total']['mae_delta'], 0)
        rows['market_spread'] = 100.
        rows['market_total'] = -100.
        self.assertEqual(report, evaluate(rows.iloc[::-1]))

    def test_cluster_sampling(self):
        delta = np.array([-2., 2., 1.])
        weeks = np.array([[2021, 1], [2021, 1], [2022, 1]])
        self.assertEqual(paired_ci(delta, weeks), [0., 1.])

    def test_reject_invalid_rows(self):
        for column, value in [('game_id', '1'), ('season', np.nan), ('week', 19),
                              ('pred_margin', np.inf), ('actual_total', -1),
                              ('home_rest', np.nan), ('source', 'live'),
                              ('model_version', 'unknown'), ('game_type', 'PRE')]:
            with self.subTest(column=column), self.assertRaises(ValueError):
                rows = games()
                rows.loc[0, column] = value
                evaluate(rows)

    def test_database_audit_before_grading(self):
        import sqlite3
        import tempfile
        from pathlib import Path
        from model.nfl.team_bias import load

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.db"
            db = sqlite3.connect(path)
            try:
                db.executescript("""
                    CREATE TABLE nfl_games(game_id, season, week, home_team, away_team,
                                           home_score, away_score, result, total);
                    CREATE TABLE nfl_predictions(game_id, season, week, home_team, away_team, source);
                    INSERT INTO nfl_games VALUES ('g',2021,1,'A','B',20,10,3,30);
                    INSERT INTO nfl_predictions VALUES ('g',2021,1,'A','B','backtest');
                """)
                with self.assertRaisesRegex(ValueError, "inconsistent"):
                    load(path)
                db.executescript("""
                    UPDATE nfl_games SET result=10;
                    INSERT INTO nfl_predictions SELECT * FROM nfl_predictions;
                """)
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    load(path)
            finally:
                db.close()
