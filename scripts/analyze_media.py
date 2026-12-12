import src.envsetup  # noqa: F401  (must be first)
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.pipeline.analyze import Analyzer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/analysis"))
    a = ap.parse_args()
    an = Analyzer()
    a.out.mkdir(parents=True, exist_ok=True)
    for p in a.paths:
        r = an.analyze(p)
        print(f"\n{p.name}: status={r.status}")
        if r.status != "ok":
            print(f"  {r.message}")
            continue
        d, fs = r.decision, np.array(r.frame_scores)
        print(f"  {d.label}  (calibrated {d.p_cal:.2f}, raw median {d.raw_score:.3f}, uncertain band {d.lo}-{d.hi})")
        print(f"  {len(fs)} frames, raw score min/median/max = {fs.min():.3f}/{np.median(fs):.3f}/{fs.max():.3f}")
        for w in r.warnings:
            print(f"  warning: {w}")
        print("  timings ms:", {k: round(v) for k, v in r.timings_ms.items()})
        strip = np.vstack([np.hstack([e["crop"] for e in r.explanations]), np.hstack([e["overlay"] for e in r.explanations])])
        cv2.imencode(".png", cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))[1].tofile(str(a.out / f"{p.stem}.png"))


if __name__ == "__main__":
    main()
