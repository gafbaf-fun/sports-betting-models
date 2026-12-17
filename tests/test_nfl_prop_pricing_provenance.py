"""Pricing-provenance regressions for ESPN NFL props.

A single unlabeled ESPN price must never be treated as a real quote on
either side, a failed later prop page must drop the whole event, and
``best_lines_by_player_prop`` must take ``last_updated`` from the
winning row.  Fully offline: parsers and patched fetchers only.
"""
import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import pandas as pd

import model.nfl.espn_props as m

try:  # discover puts tests/ on sys.path; dotted invocation does not
    from test_nfl_espn_props import COUSINS, GAME_INFO, _item
except ImportError:  # pragma: no cover
    from tests.test_nfl_espn_props import COUSINS, GAME_INFO, _item


class TestSingleUnlabeledPrice(unittest.TestCase):
    def test_single_item_single_price_is_estimated_not_real(self):
        item = _item(
            "14880", "8", "Total Passing Yards (incl. overtime)",
            236.5, "236.5", 235.5, "235.5", american=-110,
        )
        rows = m._parse_espn_event_props(
            [item], GAME_INFO, resolved_athletes=COUSINS,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["over_price"], m.DEFAULT_MAIN_PROP_ODDS)
        self.assertEqual(rows[0]["under_price"], m.DEFAULT_MAIN_PROP_ODDS)
        self.assertTrue(rows[0]["odds_estimated"])

        # Not promoted as a real quote by the best-line aggregation.
        best = m.best_lines_by_player_prop(rows)
        self.assertEqual(len(best), 1)
        self.assertTrue(bool(best.iloc[0]["odds_estimated"]))
        self.assertEqual(best.iloc[0]["over_price"], m.DEFAULT_MAIN_PROP_ODDS)
        self.assertEqual(best.iloc[0]["under_price"], m.DEFAULT_MAIN_PROP_ODDS)


class TestFetchPropItemsPartialFailure(unittest.TestCase):
    EVENT = "401873109"

    def test_failed_later_page_drops_whole_event(self):
        err = io.StringIO()
        with patch.object(
            m, "_fetch_first_prop_pages",
            return_value=[{"items": [{"x": 1}], "pageCount": 2}],
        ), patch.object(m, "_fetch_many", return_value=[None]), redirect_stderr(err):
            items = m._fetch_prop_items([self.EVENT])
        self.assertEqual(items, {self.EVENT: []})
        warning = err.getvalue()
        self.assertIn(self.EVENT, warning)
        self.assertIn("[2]", warning)

    def test_successful_later_page_keeps_all_items(self):
        with patch.object(
            m, "_fetch_first_prop_pages",
            return_value=[{"items": [{"x": 1}], "pageCount": 2}],
        ), patch.object(m, "_fetch_many", return_value=[{"items": [{"y": 2}]}]):
            items = m._fetch_prop_items([self.EVENT])
        self.assertEqual(items[self.EVENT], [{"x": 1}, {"y": 2}])


def _row(bookmaker, over_price, under_price, last_updated):
    return {
        "game_id": "2026_14_MIN_NE",
        "player_id": "00-0029604",
        "espn_player_id": "14880",
        "player_name": "Kirk Cousins",
        "team": "MIN",
        "bookmaker": bookmaker,
        "prop_type": "Passing Yards",
        "is_alternate": False,
        "over_only": False,
        "line": 236.5,
        "display_line": "236.5",
        "over_price": over_price,
        "under_price": under_price,
        "odds_estimated": False,
        "last_updated": last_updated,
    }


class TestBestLinesLastUpdated(unittest.TestCase):
    def test_last_updated_from_winning_over_row(self):
        best = m.best_lines_by_player_prop(pd.DataFrame([
            _row("A", -120, None, "2026-12-10T01:00Z"),
            _row("B", -105, None, "2026-12-10T05:00Z"),
        ]))
        self.assertEqual(len(best), 1)
        row = best.iloc[0]
        self.assertEqual(row["best_over_book"], "B")
        self.assertEqual(row["best_over_price"], -105.0)
        self.assertEqual(row["bookmaker"], "B")
        self.assertEqual(row["last_updated"], "2026-12-10T05:00Z")

    def test_last_updated_from_winning_under_when_over_winner_missing(self):
        best = m.best_lines_by_player_prop(pd.DataFrame([
            _row("A", -105, -110, None),
            _row("B", -120, -105, "2026-12-10T05:00Z"),
        ]))
        self.assertEqual(len(best), 1)
        row = best.iloc[0]
        self.assertEqual(row["best_over_book"], "A")
        self.assertEqual(row["best_under_book"], "B")
        self.assertEqual(row["last_updated"], "2026-12-10T05:00Z")


if __name__ == "__main__":
    unittest.main()
