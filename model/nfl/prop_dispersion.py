"""Offline expanding-season replay of high-usage NFL prop dispersion."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gamma, nbinom, poisson

from .prop_backtest import THRESHOLDS

USAGE = {"Rushing Yards": 12, "Receiving Yards": 6, "Receptions": 6}
GRID = np.array([0.75, 1., 1.25, 1.5, 2., 3.])


def read_folds(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    ids = ["game_id", "player_id", "market"]
    numeric = "season week usage y mu r p_pos mu_pos shape_k".split()
    if df.empty or set(df) != set(ids + numeric):
        raise ValueError("Expected nonempty prop folds with the export columns")
    for key in ids:
        df[key] = df[key].str.strip()
    if (df[ids] == "").any().any() or not df.market.isin(USAGE).all():
        raise ValueError("Invalid player, game or market")
    if df.duplicated(ids).any():
        raise ValueError("Duplicate player-game-market")
    for key in numeric:
        df[key] = pd.to_numeric(df[key].mask(df[key] == ""), errors="raise")
    if not np.isfinite(df[numeric[:4]]).all().all() or (df.usage < 0).any():
        raise ValueError("Invalid usage, outcome or date")
    for key in ("season", "week"):
        if ((df[key] <= 0) | (df[key] % 1 != 0)).any():
            raise ValueError("Invalid " + key)
        df[key] = df[key].astype(int)
    counts = df.market == "Receptions"
    c, g = df[counts], df[~counts]
    r = c.r.dropna()
    if (not np.isfinite(c.mu).all() or (c.mu < 0).any()
            or not np.isfinite(r).all() or (r <= 0).any()
            or (c.y < 0).any() or (c.y % 1 != 0).any()
            or c[["p_pos", "mu_pos", "shape_k"]].notna().any().any()):
        raise ValueError("Invalid reception parameters or count")
    if (not np.isfinite(g[["p_pos", "mu_pos", "shape_k"]]).all().all()
            or not g.p_pos.between(0, 1).all() or (g.mu_pos <= 0).any()
            or (g.shape_k <= 0).any() or g[["mu", "r"]].notna().any().any()):
        raise ValueError("Invalid yardage parameters")
    return df


def probabilities(rows, lines, multiplier):
    """Return player-game by threshold over probabilities for one market."""
    if rows.market.iloc[0] != "Receptions":
        k = rows.shape_k.to_numpy()[:, None] * multiplier
        return rows.p_pos.to_numpy()[:, None] * gamma.sf(
            lines, k, scale=rows.mu_pos.to_numpy()[:, None] / k)
    mu = rows.mu.to_numpy()[:, None]
    size = rows.r.to_numpy()[:, None] * multiplier
    nb = np.isfinite(size[:, 0])
    cut = np.floor(lines)
    result = np.empty((len(rows), len(lines)))
    result[~nb] = poisson.sf(cut, mu[~nb])
    result[nb] = nbinom.sf(cut, size[nb], size[nb] / (size[nb] + mu[nb]))
    return result


def interval(weeks, differences, draws=5000, seed=42):
    """Resample whole season-weeks, retaining player-game weighting."""
    _, group = np.unique(weeks, axis=0, return_inverse=True)
    sums = np.bincount(group.ravel(), weights=differences)
    counts = np.bincount(group.ravel())
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 1000):
        batch = means[start:start + 1000]
        sample = rng.integers(len(sums), size=(len(batch), len(sums)))
        batch[:] = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def metrics(lines, actual, baseline, adjusted, weeks):
    if not len(actual):
        return {"n": 0}

    def losses(p):
        return -np.log(np.clip(np.where(actual, p, 1 - p), 1e-15, 1))

    def scores(p):
        bias = (p - actual).mean(axis=0)
        loss = losses(p)
        return {"brier": ((p - actual) ** 2).mean(), "logloss": loss.mean(),
                "mean_absolute_bias": np.abs(bias).mean(),
                **{str(line): value for line, value in zip(lines, bias)}}

    base, new = scores(baseline), scores(adjusted)
    delta = {key: new[key] - base[key] for key in base}
    for block in (base, new, delta):
        block["bias_by_line"] = {str(x): block.pop(str(x)) for x in lines}
    changes = (adjusted - actual) ** 2 - (baseline - actual) ** 2
    paired = changes.mean(axis=1)
    for name, diffs in (("brier", changes), ("logloss", losses(adjusted) - losses(baseline))):
        delta[name + "_by_line"] = dict(zip(map(str, lines), diffs.mean(axis=0).tolist()))
        delta[name + "_ci95_by_line"] = {
            str(line): interval(weeks, diff) for line, diff in zip(lines, diffs.T)
        }
    return {"n": len(actual), "baseline": base, "adjusted": new, "delta": delta,
            "brier_delta_ci95": interval(weeks, paired)}


def evaluate_market(market, rows):
    lines = np.asarray(THRESHOLDS[market])
    high = rows.usage.to_numpy() >= USAGE[market]
    actual = rows.y.to_numpy()[:, None] > lines
    weeks = rows[["season", "week"]].to_numpy()
    baseline = probabilities(rows, lines, 1.)
    adjusted = baseline.copy()

    def subsets(mask):
        return {name: metrics(lines, actual[m], baseline[m], adjusted[m], weeks[m])
                for name, m in (("all", mask), ("high", mask & high))}

    yearly = {}
    prior_n = 0
    totals = np.zeros(len(GRID))
    for year in np.unique(weeks[:, 0]):
        current = weeks[:, 0] == year
        eligible = current & high
        choice = GRID.tolist().index(1.0)
        if prior_n >= 250:
            choice = np.argmin(totals / prior_n + 0.0001 * np.log(GRID) ** 2)
        # Freeze the choice before adding any losses from this season.
        if eligible.any():
            sample = rows[eligible]
            for i, mult in enumerate(GRID):
                p = probabilities(sample, lines, mult)
                if i == choice:
                    adjusted[eligible] = p
                totals[i] += ((p - actual[eligible]) ** 2).mean(axis=1).sum()
        yearly[str(year)] = {"multiplier": GRID[choice], "prior_high_n": prior_n,
                             **subsets(current)}
        prior_n += int(eligible.sum())
    overall = subsets(np.ones(len(rows), dtype=bool))
    for group, mask in (("all", np.ones(len(rows), dtype=bool)), ("high", high)):
        if mask.any():
            changes = (adjusted[mask] - actual[mask]) ** 2 - (baseline[mask] - actual[mask]) ** 2
            if "player_id" in rows:
                players = rows.loc[mask, "player_id"].astype(str).to_numpy(dtype=str)
                overall[group]["player_cluster_ci95"] = interval(players, changes.mean(axis=1))
            overall[group]["sensitivity_ci95_100000"] = interval(
                weeks[mask], changes.mean(axis=1), draws=100000, seed=888)
    return {"overall": overall, "yearly": yearly}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error("Output must be a new .json file")
    folds = read_folds(args.input)
    report = {market: evaluate_market(market, rows)
              for market, rows in folds.groupby("market")}
    with args.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
