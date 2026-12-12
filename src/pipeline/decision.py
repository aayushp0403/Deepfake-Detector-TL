import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..envsetup import ROOT

EPS = 1e-4
CALIBRATION = ROOT / "configs" / "calibration_effnet_b0_celebdf.json"
BAND = (0.35, 0.65)         # fixed in advance (see docs/phase3c_calibration.md)


@dataclass
class Decision:
    label: str              # likely_authentic | uncertain | likely_manipulated
    p_cal: float            # calibrated score (NOT a real-world probability; balanced-prior calibration)
    raw_score: float
    lo: float
    hi: float


def load_calibrator(path: Path = CALIBRATION):
    d = json.loads(Path(path).read_text())
    assert d["a"] > 0, "calibrator slope must be positive"
    return d["a"], d["b"]


def calibrate(score: float, a: float, b: float) -> float:
    s = float(np.clip(score, EPS, 1 - EPS))
    return float(1 / (1 + np.exp(-(a * np.log(s / (1 - s)) + b))))


def decide(raw_score: float, a: float, b: float, lo: float = BAND[0], hi: float = BAND[1]) -> Decision:
    p = calibrate(raw_score, a, b)
    label = "likely_manipulated" if p >= hi else "likely_authentic" if p <= lo else "uncertain"
    return Decision(label, p, float(raw_score), lo, hi)
