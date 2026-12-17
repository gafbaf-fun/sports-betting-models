"""Train production NFL Signal A and Signal B, and optionally walk-forward backtest."""
import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from model.nfl.backtest import run_nfl_walk_forward_backtest  # noqa: E402
from model.nfl.config import NFL_TRAINING_START_SEASON  # noqa: E402
from model.nfl.feature_store import build_nfl_training_dataset  # noqa: E402
from model.nfl.market_model import NFLSignalBTrainer  # noqa: E402
from model.nfl.model_trainer import NFLSignalATrainer  # noqa: E402


def train_production(db_path=None, model_dir=None):
    """Fit both signals on every completed game from the training start season onward."""
    db_path = db_path or config.NFL_DATABASE_PATH
    model_dir = model_dir or config.NFL_MODEL_DIR
    os.makedirs(model_dir, exist_ok=True)
    print(f"[train] loading completed games from {db_path}", flush=True)
    x_df, y_win, y_margin, y_total, meta = build_nfl_training_dataset(
        db_path, start_season=NFL_TRAINING_START_SEASON, include_playoffs=True,
    )
    seasons = meta["season"]
    print(
        f"[train] {len(x_df)} games, seasons {int(seasons.min())}-{int(seasons.max())}",
        flush=True,
    )
    signal_a = NFLSignalATrainer(model_dir=model_dir, verbose=True)
    oof_a = signal_a.fit(x_df, y_win, y_margin, y_total, meta)
    signal_b = NFLSignalBTrainer(model_dir=model_dir, verbose=True)
    oof_b = signal_b.fit(x_df, oof_a, y_win, y_margin, y_total, meta)
    signal_a.save(model_dir)
    signal_b.save(model_dir)
    print(f"[train] saved models to {model_dir}", flush=True)
    _print_metrics("Signal A", oof_a["metrics"])
    _print_metrics("Signal B", oof_b["metrics"])
    return {"signal_a": oof_a["metrics"], "signal_b": oof_b["metrics"], "model_dir": model_dir}


def _print_metrics(name, metrics):
    acc = metrics.get("winner_accuracy", metrics.get("ml_accuracy"))
    brier = metrics.get("winner_brier", metrics.get("ml_brier"))
    ece = metrics.get("winner_ece", metrics.get("ml_ece"))
    print(
        f"[train] {name}: acc={_pct(acc)} brier={_num(brier, 4)} ece={_num(ece, 4)} "
        f"margin RMSE={_num(metrics.get('margin_rmse', metrics.get('spread_rmse')))} "
        f"total RMSE={_num(metrics.get('total_rmse'))}",
        flush=True,
    )


def _pct(value):
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.1f}%"


def _num(value, digits=2):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train NFL dual-signal models and optionally backtest them")
    parser.add_argument("--db", default=None, help="Path to nfl_model.db")
    parser.add_argument("--model-dir", default=None, help="Directory for models and backtest reports")
    parser.add_argument("--backtest", action="store_true", help="Run the season-by-season walk-forward backtest")
    parser.add_argument("--skip-backtest", action="store_true", help="Train production models without the backtest")
    args = parser.parse_args(argv)
    db_path = args.db or config.NFL_DATABASE_PATH
    model_dir = args.model_dir or config.NFL_MODEL_DIR
    if args.backtest and not args.skip_backtest:
        run_nfl_walk_forward_backtest(db_path=db_path, save_dir=model_dir)
    train_production(db_path=db_path, model_dir=model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
