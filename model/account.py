"""
Real-money account balance for the betting app (shared across sports).

The balance follows settled ledger bets: `apply_settled_bets` adds each newly
settled bet's profit/loss exactly once. Setting the balance manually marks every
already-settled ledger bet as applied, because the user's real balance already
includes those results.

`set_balance` also adds the stakes of ledger bets that are still pending: the
DraftKings balance shown in the app excludes open stakes, while the balance we
store is "pre-bet" (the settlement later adds only the profit/loss).

Storage: `data/account.json`
    {"balance": float|null, "updated_at": iso, "applied_bet_ids": [...],
     "history": [{"at", "delta", "balance", "reason", "bet_id"?,
                  "reported_balance"?, "pending_stakes"?,
                  "applied_pending_ids"?, "applied_pending_count"?}, ...]}

Usage:
  /usr/bin/python3 model/account.py --show
  /usr/bin/python3 model/account.py --set 250 --reason "deposit"
  /usr/bin/python3 model/account.py --adjust -20 --reason "other sports"
"""
from datetime import datetime
import contextlib
import json
import math
import os
import sys
import tempfile

try:  # POSIX advisory locking; the app runs on macOS/Linux.
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ACCOUNT_PATH = os.path.join(DATA_DIR, "account.json")
SETTLED = ("WIN", "LOSS", "PUSH")


def _today_eastern():
    """Today's US/Eastern date as 'YYYY-MM-DD' (game dates in the ledger are Eastern)."""
    try:
        import pytz

        return datetime.now(pytz.timezone("US/Eastern")).strftime("%Y-%m-%d")
    except Exception:  # pragma: no cover - pytz is a dependency; local date as a fallback
        return datetime.now().strftime("%Y-%m-%d")


def _finite_amount(value, name, allow_negative=True):
    try:
        amount = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(amount):
        raise ValueError(f"{name} must be a finite number")
    if not allow_negative and amount < 0:
        raise ValueError(f"{name} can't be negative")
    return round(amount, 2)


def _now_iso():
    return datetime.now().isoformat(timespec="seconds")


def _empty_account():
    return {
        "balance": None,
        "updated_at": _now_iso(),
        "applied_bet_ids": [],
        "history": [],
    }


def _read_account(path):
    """Return (account, status) where status is 'missing', 'ok' or 'corrupt'."""
    path = path or ACCOUNT_PATH
    if not os.path.exists(path):
        return None, "missing"
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None, "corrupt"
    if not isinstance(data, dict):
        return None, "corrupt"
    data.setdefault("balance", None)
    balance = data["balance"]
    if balance is not None and (
        isinstance(balance, bool) or not isinstance(balance, (int, float))
        or not math.isfinite(balance)
    ):
        return None, "corrupt"
    data.setdefault("updated_at", _now_iso())
    applied = data.get("applied_bet_ids")
    if applied is not None and (
        not isinstance(applied, list) or not all(isinstance(x, str) for x in applied)
    ):
        return None, "corrupt"
    data["applied_bet_ids"] = list(applied or [])
    history = data.get("history")
    if history is not None and not isinstance(history, list):
        return None, "corrupt"
    data["history"] = list(history or [])
    return data, "ok"


def load_account(path=None):
    """Load the account file for display, returning an unset account if missing/corrupt."""
    path = path or ACCOUNT_PATH
    account, status = _read_account(path)
    if account is None:
        empty = _empty_account()
        if status == "corrupt":
            empty["corrupt"] = True
        return empty
    return account


def _load_for_write(path):
    """Load the account file for a read-modify-write; refuse to overwrite a corrupt file."""
    path = path or ACCOUNT_PATH
    account, status = _read_account(path)
    if status == "corrupt":
        raise ValueError(
            f"Account file {path} is corrupt; fix or remove it before changing the balance"
        )
    return account if account is not None else _empty_account()


@contextlib.contextmanager
def _locked(path):
    """Hold an exclusive advisory lock on `<path>.lock` around a read-modify-write."""
    path = path or ACCOUNT_PATH
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    lock_path = f"{path}.lock"
    with open(lock_path, "a") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _save_account(account, path=None):
    """Atomically write the account file (unique temp file in the same directory)."""
    path = path or ACCOUNT_PATH
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    account["updated_at"] = _now_iso()
    fd, tmp = tempfile.mkstemp(prefix=".account_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(account, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:  # pragma: no cover - defensive
            pass
    return path


def get_balance(path=None):
    """Current balance, or None when it has never been set."""
    return load_account(path).get("balance")


def load_ledger_bets():
    """All bets from the real ledger (may be empty)."""
    from model import daily_bet_tracker

    return list(daily_bet_tracker.load_ledger().get("bets") or [])


def pending_stakes(ledger_bets, exclude_ids=None):
    """Total stake of ledger bets that are still pending (open).

    `exclude_ids` skips pending bets that were already declared final and paid
    (ids in the account's applied_bet_ids), so the preview matches what
    `set_balance(include_pending=True)` will actually add.
    """
    excluded = set(exclude_ids or ())
    return round(
        sum(
            float(b.get("stake") or 0.0)
            for b in (ledger_bets or [])
            if str(b.get("status") or "").upper() == "PENDING"
            and b.get("bet_id") not in excluded
        ),
        2,
    )


def _record(account, delta, balance, reason, bet_id=None,
            reported=None, pending_stakes_added=None, applied_pending_ids=None,
            skipped_applied_pending_ids=None):
    entry = {
        "at": _now_iso(),
        "delta": round(float(delta), 2),
        "balance": round(float(balance), 2),
        "reason": reason,
    }
    if bet_id is not None:
        entry["bet_id"] = bet_id
    if reported is not None:
        entry["reported_balance"] = round(float(reported), 2)
    if pending_stakes_added is not None:
        entry["pending_stakes"] = round(float(pending_stakes_added), 2)
    if applied_pending_ids is not None:
        entry["applied_pending_ids"] = list(applied_pending_ids)
        entry["applied_pending_count"] = len(entry["applied_pending_ids"])
    if skipped_applied_pending_ids is not None:
        entry["skipped_applied_pending_ids"] = list(skipped_applied_pending_ids)
        entry["skipped_applied_pending_count"] = len(entry["skipped_applied_pending_ids"])
    account["history"].append(entry)


def _scoped_sport(sport):
    """Return 'nba' or 'nfl' when `sport` names one of them, else None."""
    if sport is None:
        return None
    key = str(sport).strip().lower()
    return key if key in ("nba", "nfl") else None


def set_balance(amount, reason="manual set", path=None, ledger_bets=None,
                include_pending=True, sport=None):
    """Set the real balance, adding open stakes and marking settled bets as applied.

    `amount` is the balance the sportsbook displays. Pending ledger bets' stakes
    are not deducted there yet, but settlement later adds only profit/loss, so
    they are added to the stored balance when `include_pending` is true.
    When `include_pending` is false the reported balance already includes the
    results of tonight's finished bets: PENDING bets dated today (US/Eastern) or
    earlier are marked applied (nothing is added) so later settlement won't count
    them again. PENDING bets for future dates are still open and their stakes
    are added as usual. When `sport` is 'nba' or 'nfl', only that sport's
    today-or-earlier pending bets are marked applied; the other sport stays open
    and its stakes are still added.
    When `ledger_bets` is None the ledger is read inside the account lock.

    Returns the stored (pre-bet) balance.
    """
    with _locked(path):
        account = _load_for_write(path)
        betting = load_ledger_bets() if ledger_bets is None else list(ledger_bets or [])
        reported = _finite_amount(amount, "Balance", allow_negative=False)
        old = account.get("balance")
        applied = set(account["applied_bet_ids"])
        applied.update(b.get("bet_id") for b in betting if b.get("status") in SETTLED
                       and b.get("bet_id"))
        pending_bets = [b for b in betting
                        if str(b.get("status") or "").upper() == "PENDING" and b.get("bet_id")]
        if include_pending:
            applied_pending_ids = []
        else:
            # Only bets dated today or earlier can be final and paid already.
            from model.daily_bet_tracker import normalize_sport

            today = _today_eastern()
            target_sport = _scoped_sport(sport)
            applied_pending_ids = sorted({
                b["bet_id"] for b in pending_bets
                if (not b.get("game_date") or str(b["game_date"])[:10] <= today)
                and (target_sport is None or normalize_sport(b.get("sport")) == target_sport)
            })
            applied.update(applied_pending_ids)
        # Pending bets already declared final+paid are in applied_bet_ids: the
        # DraftKings balance already includes them, so don't add their stakes.
        skipped_applied_pending_ids = (
            sorted({b["bet_id"] for b in pending_bets} & set(account["applied_bet_ids"]))
            if include_pending else []
        )
        added = pending_stakes(betting, exclude_ids=applied)
        balance = round(reported + added, 2)
        account["balance"] = balance
        account["applied_bet_ids"] = sorted(applied)
        delta = round(balance - old, 2) if old is not None else balance
        _record(account, delta, balance, reason,
                reported=reported, pending_stakes_added=added,
                applied_pending_ids=applied_pending_ids if not include_pending else None,
                skipped_applied_pending_ids=(
                    skipped_applied_pending_ids if include_pending else None
                ))
        _save_account(account, path)
        return balance


def adjust_balance(delta, reason, path=None):
    """Apply a manual change (e.g. other sports) to the balance."""
    with _locked(path):
        account = _load_for_write(path)
        current = account.get("balance")
        if current is None:
            raise ValueError("Set the account balance first")
        delta = _finite_amount(delta, "Adjustment")
        new_balance = round(float(current) + delta, 2)
        account["balance"] = new_balance
        _record(account, delta, new_balance, reason)
        _save_account(account, path)
        return new_balance


def apply_settled_bets(bets, path=None):
    """Add every settled, not-yet-applied bet's profit/loss to the balance.

    Idempotent. Returns the total delta applied (0 when the balance is unset).
    """
    with _locked(path):
        account = _load_for_write(path)
        if account.get("balance") is None:
            return 0
        applied = set(account["applied_bet_ids"])
        total = 0.0
        changed = False
        for bet in bets or []:
            if bet.get("status") not in SETTLED:
                continue
            bet_id = bet.get("bet_id")
            if not bet_id or bet_id in applied:
                continue
            pnl = bet.get("profit_loss")
            if pnl is None:
                continue
            pnl = round(float(pnl), 2)
            account["balance"] = round(account["balance"] + pnl, 2)
            total = round(total + pnl, 2)
            applied.add(bet_id)
            _record(account, pnl, account["balance"], f"settled {bet_id}", bet_id=bet_id)
            changed = True
        if changed:
            account["applied_bet_ids"] = sorted(applied)
            _save_account(account, path)
        return total


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Real-money account balance")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--show", action="store_true", help="Show the current balance (default)")
    group.add_argument("--set", type=float, metavar="AMOUNT", help="Set the balance manually")
    group.add_argument("--adjust", type=float, metavar="DELTA", help="Apply a manual change")
    parser.add_argument("--reason", default=None, help="Reason recorded in history")
    parser.add_argument(
        "--no-pending",
        action="store_true",
        help=(
            "With --set, treat open bets dated today or earlier as final and already "
            "paid by DraftKings: their stakes are not added and they are marked applied "
            "(use only if ALL of tonight's bets in the chosen sport are final). Bets for "
            "future dates are still counted as open."
        ),
    )
    parser.add_argument(
        "--no-pending-sport",
        choices=("all", "nba", "nfl"),
        default="all",
        help=(
            "With --no-pending, only mark today-or-earlier open bets of this sport as "
            "already paid. 'all' (default) marks every sport."
        ),
    )
    args = parser.parse_args(argv)

    if args.no_pending and args.set is None:
        parser.error("--no-pending can only be used with --set")
    if args.no_pending_sport != "all" and not args.no_pending:
        parser.error("--no-pending-sport can only be used with --no-pending")

    if args.set is not None:
        include_pending = not args.no_pending
        sport = None if args.no_pending_sport == "all" else args.no_pending_sport
        try:
            balance = set_balance(
                args.set,
                reason=args.reason or "manual set",
                include_pending=include_pending,
                sport=sport,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        added = round(float(balance) - float(args.set), 2)
        if include_pending and added > 0:
            print(
                f"DraftKings balance ${args.set:,.2f} + ${added:,.2f} open NBA stakes "
                f"= ${balance:,.2f}"
            )
        elif include_pending:
            print(f"Balance set to ${balance:,.2f}")
        elif added > 0:
            print(f"Balance set to ${balance:,.2f} (tonight's bets treated as paid; "
                  f"${added:,.2f} in future-dated open stakes added)")
        else:
            print(f"Balance set to ${balance:,.2f} (open NBA stakes not added)")
        return 0
    if args.adjust is not None:
        if not args.reason:
            parser.error("--adjust requires --reason TEXT")
        try:
            balance = adjust_balance(args.adjust, args.reason)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Balance adjusted to ${balance:,.2f}")
        return 0

    account = load_account()
    if account.get("corrupt"):
        print(f"Error: account file {ACCOUNT_PATH} is corrupt; fix or remove it, then --set "
              "the balance.", file=sys.stderr)
        return 1
    balance = account.get("balance")
    shown = "unset" if balance is None else f"${balance:,.2f}"
    print(f"Balance: {shown} (updated {account.get('updated_at')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
