"""Offline residual study. Run with python3 -m model.nfl.team_bias --db COPY --output JSON."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from model.nfl.accuracy import grade_team_predictions

YEARS = range(2021, 2027)
DRAWS = 5000
SEED = 2026


def load(db_path):
    # Audit before grading because the grader collapses repeated predictions.
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        raw = pd.read_sql_query("""
            SELECT p.game_id, g.home_score, g.away_score,
                   (p.season = g.season AND p.week = g.week
                    AND p.home_team = g.home_team AND p.away_team = g.away_team
                    AND p.home_team != p.away_team
                    AND (g.result IS NULL OR g.result = g.home_score - g.away_score)
                    AND (g.total IS NULL OR g.total = g.home_score + g.away_score)
                   ) AS consistent
            FROM nfl_predictions p LEFT JOIN nfl_games g USING (game_id)
            WHERE p.source = 'backtest'
        """, db)
    if raw.game_id.duplicated().any() or not raw.consistent.eq(1).all():
        raise ValueError("Duplicate or inconsistent backtest game")
    scores = raw[['home_score', 'away_score']].to_numpy(float)
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Invalid game scores")
    rows = grade_team_predictions(db_path, source="backtest")
    if rows.empty or set(rows.game_id) != set(raw.game_id):
        raise ValueError("Incomplete backtest grades")
    return rows


def validate(rows):
    ids = rows.game_id
    if (ids.isna().any() or ids.duplicated().any() or not ids.str.strip().ne("").all()
            or not rows.source.eq("backtest").all()
            or not rows.model_version.eq("walkforward_v1").all()):
        raise ValueError("Expected unique walkforward_v1 backtest games")
    numeric = ['season', 'week', 'home_rest', 'away_rest', 'pred_margin',
               'actual_margin', 'pred_total', 'actual_total']
    if not np.isfinite(rows[numeric].to_numpy(float)).all():
        raise ValueError("Nonfinite forecast, outcome or schedule")
    valid_week = rows.game_type.map({'WC': 19, 'DIV': 20, 'CON': 21, 'SB': 22})
    regular = rows.game_type.eq('REG') & rows.week.between(1, 18)
    if (not (regular | rows.week.eq(valid_week)).all()
            or not rows.week.mod(1).eq(0).all() or not rows.season.isin(YEARS).all()
            or (rows[['home_rest', 'away_rest']] < 0).any().any()
            or (rows.actual_total < rows.actual_margin.abs()).any()):
        raise ValueError("Inconsistent schedule or outcome")


def paired_ci(delta, clusters):
    """Sample whole weeks with replacement, retaining game weighting."""
    _, index, counts = np.unique(clusters, axis=0, return_inverse=True, return_counts=True)
    sums = np.bincount(index.ravel(), weights=delta)
    draws = np.random.default_rng(SEED).integers(len(counts), size=(DRAWS, len(counts)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(means, [.025, .975]).tolist()


def metrics(errors):
    return dict(mae=float(np.abs(errors).mean()), rmse=float(np.sqrt(np.mean(errors**2))),
                residual_bias=float(errors.mean()))


def compare(errors, adjustment, clusters):
    if not len(errors):
        return dict(n=0, champion=None, challenger=None, mae_delta=None, ci95=None)
    after = errors - adjustment
    delta = np.abs(after) - np.abs(errors)
    return dict(n=len(errors), champion=metrics(errors), challenger=metrics(after),
                mae_delta=float(delta.mean()), ci95=paired_ci(delta, clusters))


def evaluate(rows):
    validate(rows)
    rows = rows.sort_values(['season', 'week', 'game_id'])
    season = rows.season.to_numpy()
    clusters = rows[['season', 'week']].to_numpy()
    designs = {
        'margin': {'home_favorite': rows.pred_margin > 0,
                   'rest_advantage': rows.home_rest - rows.away_rest >= 2},
        'total': {'late_regular': rows.game_type.eq('REG') & rows.week.between(13, 18),
                  'playoff': rows.game_type.ne('REG')},
    }
    years = {str(y): {'n': int(sum(season == y)), 'train_n': int(sum(season < y))}
             for y in YEARS}
    overall = {'n': len(rows)}
    for target, indicators in designs.items():
        x = np.column_stack(list(indicators.values())).astype(float)
        errors = (rows['actual_' + target] - rows['pred_' + target]).to_numpy(float)
        adjustment = np.zeros(len(rows))
        groups = {name: mask.to_numpy() for name, mask in indicators.items()}
        groups['either'] = x.any(axis=1)
        if target == 'margin':
            groups['both'] = x.all(axis=1)
        for year in YEARS:
            train, test = season < year, season == year
            weights = np.zeros(2)
            if train.sum() >= 200:
                weights = Ridge(alpha=100, fit_intercept=False).fit(x[train], errors[train]).coef_
            adjustment[test] = np.clip(x[test] @ weights, -2, 2)
            years[str(year)][target] = {'weights': dict(zip(indicators, weights.tolist()))}

        for period, mask in [(overall, np.ones(len(rows), bool))] + [
                (years[str(y)], season == y) for y in YEARS]:
            result = period.setdefault(target, {})
            result.update(compare(errors[mask], adjustment[mask], clusters[mask]))
            result['groups'] = {}
            for name, group in groups.items():
                selected = mask & group
                result['groups'][name] = compare(errors[selected], adjustment[selected],
                                                 clusters[selected])
    return dict(years=years, overall=overall, source="backtest/walkforward_v1",
                residual_bias="actual minus forecast", mae_delta="challenger minus champion",
                bootstrap=dict(cluster="season-week", draws=DRAWS, seed=SEED))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error("Output must be a new .json file")
    report = evaluate(load(str(args.db)))
    with args.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
