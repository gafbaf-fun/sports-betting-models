"""
Probability calibration module based on historical bet outcomes.
"""
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CALIBRATION_MIN_SAMPLES, CALIBRATION_UPDATE_FREQUENCY, PROB_BINS
from model.database import (
    get_calibration_factors,
    get_connection,
    get_resolved_bet_count,
    get_resolved_bets_for_calibration,
    save_calibration_factor,
)


def _bin_labels(prob_bins):
    return [f"{prob_bins[i]:.2f}-{prob_bins[i + 1]:.2f}" for i in range(len(prob_bins) - 1)]


def _save_factor(cal_type, category, preds, wins, conn):
    pred_avg = float(preds.mean())
    actual_wr = float(wins.mean())
    factor = max(0.7, min(1.3, actual_wr / pred_avg if pred_avg > 0 else 1.0))
    save_calibration_factor(cal_type, category, len(preds), pred_avg, actual_wr, factor, conn)
    return {
        "factor": factor,
        "sample_count": len(preds),
        "predicted_prob_avg": pred_avg,
        "actual_win_rate": actual_wr,
    }


def calculate_prob_bin_factors(df, prob_col="model_prob", outcome_col="won",
                               min_samples=CALIBRATION_MIN_SAMPLES, prob_bins=PROB_BINS, *, conn):
    """Compute and persist probability-bin calibration factors from a DataFrame."""
    if df.empty or len(df) < min_samples:
        return {}

    labels = _bin_labels(prob_bins)
    binned = pd.cut(df[prob_col], bins=prob_bins, labels=labels, include_lowest=True)
    results = {}
    for label in labels:
        sub = df[binned == label]
        if len(sub) < min_samples:
            continue
        results[label] = _save_factor("prob_bin", label, sub[prob_col], sub[outcome_col], conn)
    return results


class CalibrationTracker:
    """Tracks and applies probability-bin, team, and bet-type calibration factors."""

    def __init__(self, min_samples=None):
        self.min_samples = min_samples or CALIBRATION_MIN_SAMPLES
        self.prob_bins = PROB_BINS
        self.factors = {"prob_bin": {}, "team": {}, "bet_type": {}}
        self._loaded = False

    def load_factors(self):
        df = get_calibration_factors()
        for row in df.to_dict("records"):
            cal_type = row["calibration_type"]
            if cal_type in self.factors:
                self.factors[cal_type][row["category"]] = {
                    "factor": row["calibration_factor"],
                    "sample_count": row["sample_count"],
                    "predicted_prob_avg": row["predicted_prob_avg"],
                    "actual_win_rate": row["actual_win_rate"],
                }
        self._loaded = True

    def _save_grouped_factors(self, cal_type, df, group_col, conn):
        for category, grp in df.groupby(group_col):
            if len(grp) < self.min_samples:
                continue
            self.factors[cal_type][category] = _save_factor(cal_type, category, grp["model_prob"], grp["won"], conn)

    def calculate_all_factors(self):
        df = get_resolved_bets_for_calibration()
        if df.empty:
            return
        df["won"] = df["correct"].astype(int)
        conn = get_connection()
        try:
            self.factors["prob_bin"].update(
                calculate_prob_bin_factors(df, "model_prob", "won", self.min_samples, self.prob_bins, conn=conn)
            )
            ml_df = df[df["bet_type"] == "moneyline"]
            if not ml_df.empty:
                self._save_grouped_factors("team", ml_df, "team_or_player", conn)
            self._save_grouped_factors("bet_type", df[df["bet_type"].isin(["moneyline", "player_prop"])], "bet_type", conn)
        finally:
            conn.close()

    def apply_calibration(self, model_prob, team=None, bet_type="moneyline"):
        if not self._loaded:
            self.load_factors()

        prob = model_prob
        bin_label = self._get_prob_bin(model_prob)
        if bin_label and bin_label in self.factors["prob_bin"]:
            prob *= self.factors["prob_bin"][bin_label]["factor"]
        if team and team in self.factors["team"]:
            prob *= 0.4 + 0.6 * self.factors["team"][team]["factor"]
        if bet_type and bet_type in self.factors["bet_type"]:
            prob *= 0.5 + 0.5 * self.factors["bet_type"][bet_type]["factor"]
        return max(0.05, min(0.95, prob))

    def _get_prob_bin(self, prob):
        for i in range(len(self.prob_bins) - 1):
            if self.prob_bins[i] <= prob < self.prob_bins[i + 1]:
                return f"{self.prob_bins[i]:.2f}-{self.prob_bins[i + 1]:.2f}"
        if prob >= self.prob_bins[-2]:
            return f"{self.prob_bins[-2]:.2f}-{self.prob_bins[-1]:.2f}"
        return None

    def has_sufficient_data(self):
        if not self._loaded:
            self.load_factors()
        return len(self.factors["prob_bin"]) >= 2


def update_calibration_if_needed(force=False, newly_resolved=1):
    """Recalculate factors when the last ``newly_resolved`` bets passed a multiple of N (or when forced)."""
    count, every = get_resolved_bet_count(), CALIBRATION_UPDATE_FREQUENCY
    if not force and count // every == (count - newly_resolved) // every:
        return False
    calibrator = CalibrationTracker()
    calibrator.calculate_all_factors()
    return True
