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


def calculate_prob_bin_factors(df, prob_col="model_prob", outcome_col="won",
                               min_samples=CALIBRATION_MIN_SAMPLES, prob_bins=PROB_BINS, conn=None):
    """Compute and persist probability-bin calibration factors from a DataFrame."""
    if df.empty or len(df) < min_samples:
        return {}

    labels = _bin_labels(prob_bins)
    binned = pd.cut(df[prob_col], bins=prob_bins, labels=labels, include_lowest=True)
    results = {}
    owns = conn is None
    if owns:
        conn = get_connection()
    try:
        for label in labels:
            sub = df[binned == label]
            if len(sub) < min_samples:
                continue
            pred_avg = float(sub[prob_col].mean())
            actual_wr = float(sub[outcome_col].mean())
            factor = max(0.7, min(1.3, actual_wr / pred_avg if pred_avg > 0 else 1.0))
            results[label] = {
                "factor": factor,
                "sample_count": len(sub),
                "predicted_prob_avg": pred_avg,
                "actual_win_rate": actual_wr,
            }
            save_calibration_factor("prob_bin", label, len(sub), pred_avg, actual_wr, factor, conn)
    finally:
        if owns:
            conn.close()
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
            n = len(grp)
            if n < self.min_samples:
                continue
            pred_avg = float(grp["model_prob"].mean())
            actual_wr = float(grp["won"].mean())
            factor = max(0.7, min(1.3, actual_wr / pred_avg if pred_avg > 0 else 1.0))
            self.factors[cal_type][category] = {
                "factor": factor,
                "sample_count": n,
                "predicted_prob_avg": pred_avg,
                "actual_win_rate": actual_wr,
            }
            save_calibration_factor(cal_type, category, n, pred_avg, actual_wr, factor, conn)

    def calculate_all_factors(self):
        df = get_resolved_bets_for_calibration()
        if df.empty:
            return
        df["won"] = df["correct"].astype(int)
        conn = get_connection()
        try:
            self.factors["prob_bin"].update(
                calculate_prob_bin_factors(df, "model_prob", "won", self.min_samples, self.prob_bins, conn)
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

    def get_factors_summary(self):
        if not self._loaded:
            self.load_factors()
        return {
            cal_type: {
                cat: {
                    "factor": round(d["factor"], 3),
                    "samples": d["sample_count"],
                    "predicted": round(d["predicted_prob_avg"], 3),
                    "actual": round(d["actual_win_rate"], 3),
                }
                for cat, d in factors.items()
            }
            for cal_type, factors in self.factors.items()
        }

    def has_sufficient_data(self):
        if not self._loaded:
            self.load_factors()
        return len(self.factors["prob_bin"]) >= 2


def update_calibration_if_needed(force=False):
    """Recalculate calibration factors every N resolved bets (or when forced)."""
    if not force and get_resolved_bet_count() % CALIBRATION_UPDATE_FREQUENCY != 0:
        return False
    calibrator = CalibrationTracker()
    calibrator.calculate_all_factors()
    return True
