"""
Dual-signal consensus predictor.

Signal A is the fundamentals ensemble. Signal B is the market-anchored residual.
A side is promotable only when both have positive EV, Signal B clears the
threshold plus any key-number hook buffer, and the fundamentals signal is not
wildly far from the close.
"""
import json
import math
import os
import sqlite3
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from model.nfl.config import (  # noqa: E402
    NFL_MAX_PROB_DIVERGENCE,
    NFL_MAX_SPREAD_DIVERGENCE,
    NFL_MAX_TOTAL_DIVERGENCE,
    normalize_nfl_team_abbrev,
)
from model.nfl.espn_odds import get_qb_injury_flags  # noqa: E402
from model.nfl.feature_store import QB_DIAGNOSTIC_KEYS, NFLFeatureEngine  # noqa: E402
from model.nfl.key_numbers import (  # noqa: E402
    DEFAULT_MARGIN_STD,
    DEFAULT_TOTAL_STD,
    american_to_decimal,
    anchored_spread_cover_probs,
    anchored_total_probs,
    devig_two_way,
    key_number_hook_penalty,
    push_aware_ev,
    spread_cover_probs,
    total_probs,
)
from model.nfl.market_model import NFLSignalBTrainer, coerce_american  # noqa: E402
from model.nfl.model_trainer import NFLSignalATrainer  # noqa: E402

MARKETS = ("moneyline", "spread", "total")
MARKET_SIDES = {
    "moneyline": ("home", "away"),
    "spread": ("home", "away"),
    "total": ("over", "under"),
}
TOTAL_DIVERGENCE_CAP = NFL_MAX_TOTAL_DIVERGENCE  # backward-compatible alias
ODDS_FIELDS = (
    "home_moneyline", "away_moneyline", "spread_line",
    "home_spread_odds", "away_spread_odds", "total_line", "over_odds", "under_odds",
)
WEATHER_KEYS = ("is_dome", "wind_mph", "wind_over_12", "wind_x_pass_rate", "temp_below_35")
_STATUS = {
    "q": "Questionable",
    "questionable": "Questionable",
    "d": "Doubtful",
    "doubtful": "Doubtful",
    "o": "Out",
    "out": "Out",
    "ir": "Injured Reserve",
    "injured reserve": "Injured Reserve",
    "injured-reserve": "Injured Reserve",
    "pup": "Injured Reserve",
}
_PREDICTORS = {}
_MODEL_FILES = (
    "nfl_signal_a.joblib",
    "nfl_signal_b.joblib",
    "nfl_signal_a_metadata.json",
    "nfl_signal_b_metadata.json",
)


def _file_sig(path):
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def _model_dir_sig(model_dir):
    return tuple(_file_sig(os.path.join(model_dir, name)) for name in _MODEL_FILES)


def _db_sig(db_path):
    file_sigs = (_file_sig(db_path), _file_sig(db_path + "-wal"))
    if not db_path or not os.path.exists(db_path):
        return (file_sigs, None)
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.execute("PRAGMA query_only=ON")
        try:
            games = conn.execute(
                "SELECT COUNT(*), COUNT(home_score), "
                "SUM(COALESCE(home_score, 0) + COALESCE(away_score, 0)), MAX(updated_at) "
                "FROM nfl_games"
            ).fetchone()
            team_stats = conn.execute(
                "SELECT COUNT(*), MAX(updated_at) FROM nfl_team_week_stats"
            ).fetchone()
            qb_stats = conn.execute(
                "SELECT COUNT(*), MAX(updated_at) FROM nfl_qb_week_stats"
            ).fetchone()
            injuries = conn.execute(
                "SELECT COUNT(*), MAX(date_modified) FROM nfl_injuries"
            ).fetchone()
            return (file_sigs, (games, team_stats, qb_stats, injuries))
        finally:
            conn.close()
    except Exception:
        return (file_sigs, None)


def fractional_kelly(p_win, p_loss, american_odds, fraction=0.25, max_full_kelly=0.25):
    """Push-aware fractional Kelly stake as a fraction of bankroll.

    Full Kelly is ``(p_win * b - p_loss) / (b * (p_win + p_loss))`` with
    ``b = decimal - 1``. The returned stake is ``fraction`` of that, and the
    full-Kelly input is capped so one number cannot dominate the bankroll.
    """
    try:
        b = american_to_decimal(american_odds) - 1.0
    except (TypeError, ValueError):
        return 0.0
    p_win = float(p_win)
    p_loss = float(p_loss)
    mass = p_win + p_loss
    if b <= 0 or mass <= 0 or not math.isfinite(b):
        return 0.0
    full = (p_win * b - p_loss) / (b * mass)
    if not math.isfinite(full) or full <= 0:
        return 0.0
    full = min(full, float(max_full_kelly))
    return float(fraction) * full


def _finite(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _quote(p_win, p_loss, p_push, american_odds, mkt_prob):
    p_win = max(0.0, float(p_win))
    p_loss = max(0.0, float(p_loss))
    p_push = max(0.0, float(p_push))
    total = p_win + p_loss + p_push
    if total > 1.0 + 1e-6 and total > 0:
        p_win, p_loss, p_push = p_win / total, p_loss / total, p_push / total
    elif p_win + p_loss > 1.0 + 1e-8:
        scale = p_win + p_loss
        p_win, p_loss, p_push = p_win / scale, p_loss / scale, 0.0
    ev = float(push_aware_ev(p_win, p_loss, american_odds))
    return {
        "p_win": float(p_win),
        "p_loss": float(p_loss),
        "p_push": float(p_push),
        "ev": ev,
        "odds": float(american_odds),
        "mkt_prob": float(mkt_prob),
        "model_prob": float(p_win),
    }


def _devig(odds_a, odds_b):
    try:
        return devig_two_way(odds_a, odds_b)
    except (ValueError, ArithmeticError, ZeroDivisionError):
        return None


def price_signal(signal, odds_dict):
    """Win/loss/push probabilities and push-aware EV for each side of each market."""
    signal = signal or {}
    odds = odds_dict or {}
    priced = {"moneyline": None, "spread": None, "total": None}

    home_ml = coerce_american(odds.get("home_moneyline"))
    away_ml = coerce_american(odds.get("away_moneyline"))
    home_p = _finite(signal.get("home_win_prob"))
    if home_ml is not None and away_ml is not None and home_p is not None:
        away_p = _finite(signal.get("away_win_prob"))
        if away_p is None:
            away_p = 1.0 - home_p
        fair = _devig(home_ml, away_ml)
        if fair is not None:
            priced["moneyline"] = {
                "home": _quote(home_p, away_p, max(0.0, 1.0 - home_p - away_p), home_ml, fair[0]),
                "away": _quote(away_p, home_p, max(0.0, 1.0 - home_p - away_p), away_ml, fair[1]),
            }

    spread = _finite(odds.get("spread_line"))
    margin = _finite(signal.get("pred_margin"))
    if spread is not None and margin is not None:
        std = _finite(signal.get("margin_std")) or DEFAULT_MARGIN_STD
        weights = signal["margin_key_weights"] if "margin_key_weights" in signal else None
        home_odds = coerce_american(odds.get("home_spread_odds"), default=-110)
        away_odds = coerce_american(odds.get("away_spread_odds"), default=-110)
        # De-vig first: the key-number PMF is anchored to the market's fair
        # ex-push cover probability, then shifted by the model's edge.
        fair = _devig(home_odds, away_odds)
        cover = None
        if fair is not None:
            try:
                cover = anchored_spread_cover_probs(
                    margin, spread, std, market_home_cover_prob=fair[0], key_weights=weights,
                )
            except (ValueError, TypeError):
                cover = None
        if cover is not None and fair is not None:
            priced["spread"] = {
                "home": _quote(cover["home_cover"], cover["away_cover"], cover["push"], home_odds, fair[0]),
                "away": _quote(cover["away_cover"], cover["home_cover"], cover["push"], away_odds, fair[1]),
            }

    total_line = _finite(odds.get("total_line"))
    pred_total = _finite(signal.get("pred_total"))
    if total_line is not None and pred_total is not None:
        std = _finite(signal.get("total_std")) or DEFAULT_TOTAL_STD
        weights = signal["total_key_weights"] if "total_key_weights" in signal else None
        over_odds = coerce_american(odds.get("over_odds"), default=-110)
        under_odds = coerce_american(odds.get("under_odds"), default=-110)
        fair = _devig(over_odds, under_odds)
        totals = None
        if fair is not None:
            try:
                totals = anchored_total_probs(
                    pred_total, total_line, std, market_over_prob=fair[0], integer_weights=weights,
                )
            except (ValueError, TypeError):
                totals = None
        if totals is not None and fair is not None:
            priced["total"] = {
                "over": _quote(totals["over"], totals["under"], totals["push"], over_odds, fair[0]),
                "under": _quote(totals["under"], totals["over"], totals["push"], under_odds, fair[1]),
            }
    return priced


def _divergence_reasons(market, side_quote, signal_a, odds):
    reasons = []
    mkt_p = float(side_quote["mkt_prob"])
    model_p = float(side_quote["model_prob"])
    if mkt_p > 1e-8 and model_p > mkt_p * NFL_MAX_PROB_DIVERGENCE:
        reasons.append("prob_divergence")
    spread = _finite((odds or {}).get("spread_line"))
    total_line = _finite((odds or {}).get("total_line"))
    pred_margin = _finite((signal_a or {}).get("pred_margin"))
    pred_total = _finite((signal_a or {}).get("pred_total"))
    # Each point-divergence check only gates the market it describes: a wild
    # fundamentals total must not block a spread/moneyline bet and vice versa.
    if market in ("spread", "moneyline") and spread is not None and pred_margin is not None:
        if abs(pred_margin - (-spread)) > NFL_MAX_SPREAD_DIVERGENCE:
            reasons.append("spread_divergence")
    if market == "total" and total_line is not None and pred_total is not None:
        if abs(pred_total - total_line) > NFL_MAX_TOTAL_DIVERGENCE:
            reasons.append("total_divergence")
    return reasons


# (flag substring, warning label). Every active live QB injury flag surfaces a
# warning; only an unconfirmed assumed starter blocks (see decide_consensus).
QB_WARNING_FLAGS = (
    ("questionable", "questionable_qb"),
    ("doubtful", "doubtful_qb"),
    ("qb_out", "qb_out"),
    ("qb_ir", "qb_ir"),
)
STARTER_BLOCK_STATUSES = ("Out", "Doubtful", "Injured Reserve")


def _blank_market(priced=False):
    return {
        "consensus_passed": False,
        "side": None,
        "ev_a": None,
        "ev_b": None,
        "threshold": None,
        "hook_penalty": 0.0,
        "block_reasons": [],
        "kelly_fraction": 0.0,
        "stake_fraction": 0.0,
        "p_win": None,
        "p_loss": None,
        "p_push": None,
        "american_odds": None,
        "priced": priced,
        "warnings": [],
        "has_questionable_qb": False,
        "has_qb_injury_alert": False,
    }


def _qb_flag_warnings(flags):
    warnings = []
    for token, label in QB_WARNING_FLAGS:
        for key, value in flags.items():
            if bool(value) and token in str(key).lower() and label not in warnings:
                warnings.append(label)
    return warnings


def _assumed_starter_injured(qb_context):
    """True when a team's assumed starter (no explicit QB id) is Out/Doubtful/IR live."""
    ctx = qb_context or {}
    for side in ("home", "away"):
        if ctx.get(f"{side}_qb_id_override"):
            continue
        status = ctx.get(f"{side}_assumed_starter_injury_status")
        if status in STARTER_BLOCK_STATUSES or bool(ctx.get(f"{side}_qb_starter_out_fallback")):
            return True
    return False


def _signal_b_no_edge(market, quote_b, signal_b_market_only):
    if market != "moneyline" or not quote_b:
        return False
    if signal_b_market_only:
        return True
    return abs(float(quote_b["model_prob"]) - float(quote_b["mkt_prob"])) < 1e-6


def decide_consensus(quotes_a, quotes_b, signal_a, odds_dict, ev_thresholds=None, qb_flags=None,
                     qb_context=None, signal_b=None):
    """Apply the consensus rule to already-priced Signal A and Signal B quotes.

    ``qb_context`` (optional) carries the feature engine's assumed-starter
    diagnostics; ``signal_b`` (optional) lets the gate tell a moneyline that
    Signal B shrank fully to the close (``"signal_b_no_edge"``) apart from a
    genuine side disagreement.
    """
    thresholds = dict(getattr(config, "NFL_EV_THRESHOLDS", {}) or {})
    thresholds.setdefault("moneyline", 0.04)
    thresholds.setdefault("spread", 0.04)
    thresholds.setdefault("total", 0.04)
    if ev_thresholds:
        thresholds.update(ev_thresholds)
    flags = dict(qb_flags or {})
    warnings = _qb_flag_warnings(flags)
    has_questionable = "questionable_qb" in warnings
    starter_unconfirmed = _assumed_starter_injured(qb_context)
    if starter_unconfirmed:
        warnings.append("assumed_starter_qb_injured")
    has_alert = bool(warnings)
    ml_market_only = bool((signal_b or {}).get("ml_market_only"))
    result = {
        "qb_flags": flags,
        "has_questionable_qb": has_questionable,
        "has_qb_injury_alert": has_alert,
        "qb_starter_unconfirmed": starter_unconfirmed,
        "warnings": warnings,
    }

    def _blank(priced, threshold):
        blank = _blank_market(priced=priced)
        blank["threshold"] = threshold
        blank["warnings"] = list(warnings)
        blank["has_questionable_qb"] = has_questionable
        blank["has_qb_injury_alert"] = has_alert
        return blank

    for market in MARKETS:
        threshold = float(thresholds.get(market, 0.04))
        qa = (quotes_a or {}).get(market)
        qb = (quotes_b or {}).get(market)
        if not qa or not qb:
            result[market] = _blank(False, threshold)
            continue
        no_edge_any = any(
            _signal_b_no_edge(market, qb[name], ml_market_only) for name in MARKET_SIDES[market]
        )
        positive = [side for side in MARKET_SIDES[market] if qa[side]["ev"] > 0]
        if not positive:
            blank = _blank(True, threshold)
            if no_edge_any:
                blank["block_reasons"] = ["signal_b_no_edge"]
            blank["sides"] = {"signal_a": qa, "signal_b": qb}
            result[market] = blank
            continue
        side = max(positive, key=lambda name: qa[name]["ev"])
        ev_a = float(qa[side]["ev"])
        ev_b = float(qb[side]["ev"])
        hook = 0.0
        if market == "spread":
            spread = _finite((odds_dict or {}).get("spread_line"))
            if spread is not None:
                hook = float(key_number_hook_penalty(spread, side=side))
        reasons = []
        no_edge = _signal_b_no_edge(market, qb[side], ml_market_only)
        if no_edge:
            reasons.append("signal_b_no_edge")
        elif ev_b <= 0:
            reasons.append("side_disagreement")
        if ev_a + 1e-12 < threshold:
            reasons.append("below_threshold")
        need_b = threshold + hook
        if not no_edge and ev_b + 1e-12 < need_b:
            if hook > 0 and ev_b + 1e-12 >= threshold:
                reasons.append("hook_buffer")
            elif ev_b + 1e-12 < threshold and "below_threshold" not in reasons:
                reasons.append("below_threshold")
        reasons.extend(_divergence_reasons(market, qa[side], signal_a, odds_dict))
        if starter_unconfirmed:
            reasons.append("qb_starter_unconfirmed")
        deduped = []
        for reason in reasons:
            if reason not in deduped:
                deduped.append(reason)
        passed = not deduped
        stake = 0.0
        if passed:
            stake = fractional_kelly(qb[side]["p_win"], qb[side]["p_loss"], qb[side]["odds"])
        result[market] = {
            "consensus_passed": passed,
            "side": side,
            "ev_a": ev_a,
            "ev_b": ev_b,
            "threshold": threshold,
            "hook_penalty": hook,
            "block_reasons": deduped,
            "kelly_fraction": stake,
            "stake_fraction": stake,
            "p_win": qb[side]["p_win"],
            "p_loss": qb[side]["p_loss"],
            "p_push": qb[side]["p_push"],
            "american_odds": qb[side]["odds"],
            "priced": True,
            "warnings": list(warnings),
            "has_questionable_qb": has_questionable,
            "has_qb_injury_alert": has_alert,
            "sides": {"signal_a": qa, "signal_b": qb},
        }
    return result


def evaluate_consensus_gate(signal_a, signal_b, odds_dict, qb_flags=None, ev_thresholds=None,
                            qb_context=None):
    """Price both signals and return the moneyline, spread, and total gate."""
    quotes_a = price_signal(signal_a, odds_dict)
    quotes_b = price_signal(signal_b, odds_dict)
    return decide_consensus(
        quotes_a, quotes_b, signal_a, odds_dict, ev_thresholds=ev_thresholds, qb_flags=qb_flags,
        qb_context=qb_context, signal_b=signal_b,
    )


def _resolve_odds(odds_dict, game_meta):
    merged = {}
    for key in ODDS_FIELDS:
        value = None
        if odds_dict and key in odds_dict:
            value = odds_dict.get(key)
        if value is None and game_meta and key in game_meta:
            value = game_meta.get(key)
        if value is not None:
            merged[key] = value
    return merged


def _coerce_injuries(injuries_by_team):
    coerced = {}
    for team, rows in (injuries_by_team or {}).items():
        canon = normalize_nfl_team_abbrev(team) or team
        cleaned = []
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            item = dict(row)
            position = str(item.get("position") or "").strip().upper()
            if item.get("is_qb") or position == "QB":
                item["is_qb"] = True
            raw = item.get("status") or item.get("report_status") or ""
            key = str(raw).strip().lower()
            item["status"] = _STATUS.get(key, str(raw).strip().title() if raw else raw)
            cleaned.append(item)
        coerced[canon] = cleaned
    return coerced


class NFLPredictor:
    """Loads both saved signals and prices one matchup from the feature engine."""

    def __init__(self, db_path=None, model_dir=None):
        self.db_path = os.path.abspath(db_path or config.NFL_DATABASE_PATH)
        self.model_dir = os.path.abspath(model_dir or config.NFL_MODEL_DIR)
        self.signal_a = NFLSignalATrainer.load(self.model_dir)
        self.signal_b = NFLSignalBTrainer.load(self.model_dir)
        # Version captured at load time (process-cached predictor keeps this
        # even if metadata on disk is later replaced by a promotion).
        self.model_version = None
        for _name in ("nfl_signal_a_metadata.json", "nfl_signal_b_metadata.json"):
            try:
                with open(os.path.join(self.model_dir, _name), encoding="utf-8") as _fh:
                    _payload = json.load(_fh)
            except (OSError, ValueError):
                continue
            if isinstance(_payload, dict) and _payload.get("model_version"):
                self.model_version = str(_payload["model_version"])
                break
        self.engine = None
        self._engine_key = None
        self._engine_db_sig = None
        self._model_sig = _model_dir_sig(self.model_dir)

    def _engine_through(self, season, week):
        season = int(season)
        week = int(week)
        if week <= 1:
            through = (season, 0)
        else:
            through = (season, week - 1)
        db_sig = _db_sig(self.db_path)
        if self.engine is None or self._engine_key != through or self._engine_db_sig != db_sig:
            self.engine = NFLFeatureEngine().fit_from_db(
                self.db_path, through_season=through[0], through_week=through[1],
            )
            self._engine_key = through
            self._engine_db_sig = db_sig
        return self.engine

    def predict_game(
        self, home_team, away_team, season, week,
        odds_dict=None, game_meta=None, weather=None, injuries_by_team=None,
        home_qb_id=None, away_qb_id=None,
    ):
        home = normalize_nfl_team_abbrev(home_team) or home_team
        away = normalize_nfl_team_abbrev(away_team) or away_team
        features = self._engine_through(season, week).build_matchup_features(
            home, away, int(season), int(week),
            game_meta=game_meta, weather=weather, injuries_by_team=injuries_by_team,
            home_qb_id=home_qb_id, away_qb_id=away_qb_id,
        )
        signal_a = self.signal_a.predict_row(
            features,
            elo_expected_margin=features.get("elo_expected_margin"),
            elo_win_prob=features.get("elo_win_prob"),
        )
        odds = _resolve_odds(odds_dict, game_meta)
        signal_b = self.signal_b.predict_row(features, signal_a, odds)
        qb_flags = get_qb_injury_flags(home, away, _coerce_injuries(injuries_by_team))
        qb_context = {key: features.get(key) for key in QB_DIAGNOSTIC_KEYS}
        qb_context["home_qb_id_override"] = home_qb_id is not None
        qb_context["away_qb_id_override"] = away_qb_id is not None
        consensus = evaluate_consensus_gate(
            signal_a, signal_b, odds, qb_flags=qb_flags, qb_context=qb_context,
        )
        return {
            "home_team": home,
            "away_team": away,
            "season": int(season),
            "week": int(week),
            "signal_a": signal_a,
            "signal_b": signal_b,
            "consensus": consensus,
            "features": features,
            "odds": odds,
            "diagnostics": {
                "elo_expected_margin": features.get("elo_expected_margin"),
                "elo_win_prob": features.get("elo_win_prob"),
                "home_elo": features.get("home_elo"),
                "away_elo": features.get("away_elo"),
                "qb_adj_elo_diff": features.get("qb_adj_elo_diff"),
                "weather": {key: features.get(key) for key in WEATHER_KEYS},
                "weather_input": weather,
                "injuries": {
                    # home_inj - away_inj: > 0 means HOME carries more injury load.
                    "non_qb_injury_diff": features.get("non_qb_injury_diff"),
                    "home_minus_away_injury_load": features.get("non_qb_injury_diff"),
                    "combined_non_qb_injury": features.get("combined_non_qb_injury"),
                },
                "qb_flags": qb_flags,
                "qb_context": qb_context,
                "has_questionable_qb": consensus["has_questionable_qb"],
                "has_qb_injury_alert": consensus["has_qb_injury_alert"],
            },
        }


def get_nfl_predictor(db_path=None, model_dir=None):
    """Return a process-cached predictor for this database and model directory."""
    db_key = os.path.abspath(db_path or config.NFL_DATABASE_PATH)
    model_key = os.path.abspath(model_dir or config.NFL_MODEL_DIR)
    key = (db_key, model_key)
    model_sig = _model_dir_sig(model_key)
    cached = _PREDICTORS.get(key)
    if cached is None or getattr(cached, "_model_sig", None) != model_sig:
        predictor = NFLPredictor(db_path=db_key, model_dir=model_key)
        predictor._model_sig = model_sig
        _PREDICTORS[key] = predictor
    return _PREDICTORS[key]


def predict_nfl_game(
    home_team, away_team, season, week,
    odds_dict=None, game_meta=None, weather=None, injuries_by_team=None,
    home_qb_id=None, away_qb_id=None,
):
    """Predict one NFL game with the cached production models."""
    return get_nfl_predictor().predict_game(
        home_team, away_team, season, week,
        odds_dict=odds_dict, game_meta=game_meta, weather=weather,
        injuries_by_team=injuries_by_team, home_qb_id=home_qb_id, away_qb_id=away_qb_id,
    )
