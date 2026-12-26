"""Offline NFL card safety and quote provenance regressions."""
import unittest
from unittest.mock import patch

import pandas as pd

from model.nfl import prop_card as pc
try:  # discover puts tests/ on sys.path; dotted invocation does not
    from test_nfl_prop_card import ESPN1, GAME, NOW, _fair_row, _go_row, _scored_row, _slate
except ImportError:  # pragma: no cover
    from tests.test_nfl_prop_card import ESPN1, GAME, NOW, _fair_row, _go_row, _scored_row, _slate


def assemble(*rows, **settings):
    return pc.assemble_nfl_prop_card(_slate(rows), now=NOW, **settings)


class ExposureTests(unittest.TestCase):
    def test_budget_is_shared_across_games(self):
        rows = [_go_row(player_id=str(i), game_id=str(i), kelly_stake_frac=.18)
                for i in range(4)]
        for whole, bank, stakes in [(True, 100, [18, 7]), (False, 10.03, [1.8, .7]),
                                    (True, 3.99, []), (False, .03, [])]:
            with self.subTest(bank=bank):
                card = assemble(*rows, bankroll=bank, whole_dollars=whole)
                self.assertEqual([p["stake"] for p in card["picks"]], stakes)
                self.assertLessEqual(card["total_recommended_stake"], bank * pc.MAX_WEEKLY_PROP_EXPOSURE)

    def test_no_rounding_up_to_minimum(self):
        for whole, kelly in [(True, .0099), (False, .000099), (False, 0)]:
            self.assertFalse(assemble(_go_row(kelly_stake_frac=kelly), whole_dollars=whole)["picks"])

    def test_questionable_does_not_bypass_population(self):
        for fields in ({"prior_games": 0}, {"in_training_population": False}):
            self.assertFalse(assemble(_fair_row(injury_status="Questionable", **fields))["fair_odds_shopping"])

    def test_unavailable_under(self):
        fields = dict(over_only=True, best_side="under", over_ev=None, under_ev=.12)
        for row in (_go_row(**fields), _scored_row(**fields)):
            card = assemble(row)
            self.assertFalse(card["picks"] or card["priced_leans"])
            ladder = card["ladders"][0]
            self.assertIsNone(ladder["best_priced_rung"])
            self.assertIsNone(ladder["rungs"][0]["best_side"])

    def test_invalid_live_quotes_and_kickoffs(self):
        for fields in ({"over_ev": -.1}, {"p_over": .2}, {"over_price": 99},
                       {"over_price": None}, {"over_price": float("inf")},
                       {"commence_time": None}, {"commence_time": NOW.isoformat()}):
            with self.subTest(fields=fields):
                self.assertFalse(assemble(_go_row(**fields))["picks"])

    def test_started_cached_game_has_no_shopping_targets_or_ladders(self):
        card = assemble(_fair_row(commence_time=NOW.isoformat()))
        self.assertFalse(card["fair_odds_shopping"])
        self.assertFalse(card["ladders"])

    def test_books_banner_and_estimates(self):
        row = _go_row(best_side="under", under_ev=.12, over_ev=-.1, p_under=.6,
                      p_over=.4, best_under_book="UnderBook", best_over_book="OverBook")
        card = assemble(row)
        self.assertFalse(card["informational_only"])
        self.assertIn("Passing Yards", card["go_live_banner"])
        for quote in (card["picks"][0], card["ladders"][0]["best_priced_rung"]):
            self.assertEqual(quote["bookmaker"], "UnderBook")
            self.assertEqual(quote["best_over_book"], "OverBook")
            self.assertEqual(quote["fair_under_odds"], 150)
        info = assemble(dict(row, odds_estimated=True), _fair_row())
        self.assertEqual(info["total_recommended_stake"], 0)
        self.assertEqual(info["priced_leans"][0]["pricing_badge"], "[EST -110]")
        self.assertIn("Under 224.5 Passing Yards", pc.render_nfl_prop_card_markdown(info))


class FeedTests(unittest.TestCase):
    def setUp(self):
        for name in ("fetch_espn_nfl_odds", "fetch_espn_nfl_weather", "fetch_espn_nfl_injuries",
                     "fetch_nfl_player_props", "predict_nfl_props", "_load_backtest_verdicts"):
            mock = patch.object(pc, name, return_value={})
            setattr(self, name, mock.start())
            self.addCleanup(mock.stop)
        self.predict_nfl_props.side_effect = lambda frame, **kwargs: frame

    def test_offline_injection_filters_bad_times_and_cross_team_names(self):
        rows = [_scored_row(), _scored_row(commence_time=None, player_id="missing"),
                _scored_row(commence_time="invalid", player_id="bad")]
        slate = pc.score_nfl_props_slate(props_df=rows, now=NOW, injuries_by_team={
            "NE": [{"player": "Alpha Receiver", "status": "Out"}]})
        self.assertEqual([r["injury_status"] for r in slate["props"]], [None])
        self.fetch_espn_nfl_weather.assert_not_called()
        self.fetch_espn_nfl_odds.assert_not_called()
        self.fetch_nfl_player_props.assert_not_called()

    def test_outdoor_and_injury_failure(self):
        self.fetch_nfl_player_props.return_value = (pd.DataFrame([_scored_row(injury_status="Out")]), None)
        self.fetch_espn_nfl_injuries.side_effect = OSError("offline")
        self.fetch_espn_nfl_weather.return_value = {ESPN1: {"wind": 19}}
        slate = pc.score_nfl_props_slate(now=NOW)
        self.assertEqual(slate["props"][0]["injury_status"], "Out")
        self.assertEqual(self.predict_nfl_props.call_args.kwargs["weather_by_game"][GAME]["wind"], 19)
