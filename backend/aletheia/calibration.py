"""Decision thresholds and the measurements behind them. Written by scripts/calibrate.py, never edited by hand."""
import json
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).with_name("calibration.json")


@lru_cache
def _all() -> dict:
    return json.loads(PATH.read_text("utf-8")) if PATH.is_file() else {}


def get(check: str) -> dict:
    entry = _all().get(check)
    if entry is None:
        raise RuntimeError(f"No calibration is recorded for the {check} check.")
    return entry


def everything() -> dict:
    return _all()


def band(check: str, score: float) -> str:
    entry = get(check)
    if score >= entry["signal_at"]:
        return "signals_found"
    if score <= entry["clear_at"]:
        return "no_signals_found"
    return "inconclusive"


def public(check: str) -> dict:
    entry = get(check)
    return {k: entry[k] for k in ("signal_at", "clear_at", "basis", "held_out", "date") if k in entry}
