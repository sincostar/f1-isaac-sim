"""Carton variant names shared by the runner and dashboard."""

import json
from pathlib import Path

DEFAULT_CARTON = "f5_rebound"
MODELS = {
    DEFAULT_CARTON: "F5 分段回弹纸箱 (400×300×300)",
    "original": "F5 原版弹簧纸箱 (400×300×300)",
    "f4_rebound": "F4 分段回弹纸箱 (400×300×200)",
    "f4_original": "F4 原版弹簧纸箱 (400×300×200)",
    "f2s_rebound": "F2S 分段回弹纸箱 (200×200×150)",
    "f2s_original": "F2S 原版弹簧纸箱 (200×200×150)",
}
REBOUND_MODELS = frozenset({DEFAULT_CARTON, "f4_rebound", "f2s_rebound"})
PREFERENCE = Path(__file__).resolve().parents[2] / "runs" / "carton-selection.json"


def canonical_carton(name: str) -> str:
    """Read the F5 key used by earlier recordings and saved preferences."""
    return DEFAULT_CARTON if name == "rebound" else name


def is_rebound_carton(name: str) -> bool:
    return canonical_carton(name) in REBOUND_MODELS


def selected_carton():
    try:
        value = canonical_carton(json.loads(PREFERENCE.read_text(encoding="utf-8")))
        if value in MODELS:
            return value
    except FileNotFoundError:
        pass
    return DEFAULT_CARTON
