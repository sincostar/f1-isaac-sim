"""Carton variant names shared by the runner and dashboard."""

import json
from pathlib import Path

MODELS = {
    "rebound": "F5 分段回弹纸箱 (400×300×300)",
    "original": "F5 原版弹簧纸箱 (400×300×300)",
    "f4_rebound": "F4 分段回弹纸箱 (400×300×200)",
    "f4_original": "F4 原版弹簧纸箱 (400×300×200)",
    "f2s_rebound": "F2S 分段回弹纸箱 (200×200×150)",
    "f2s_original": "F2S 原版弹簧纸箱 (200×200×150)",
}
REBOUND_MODELS = frozenset({"rebound", "f4_rebound", "f2s_rebound"})
PREFERENCE = Path(__file__).resolve().parents[2] / "runs" / "carton-selection.json"


def is_rebound_carton(name: str) -> bool:
    return name in REBOUND_MODELS


def selected_carton():
    try:
        value = json.loads(PREFERENCE.read_text(encoding="utf-8"))
        if value in MODELS:
            return value
    except FileNotFoundError:
        pass
    return "rebound"
