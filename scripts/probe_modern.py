import src.envsetup  # noqa: F401  (must be first)
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.sanity_check_models import load_labeled
from src.pipeline.analyze import Analyzer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("samples/modern"), help="contains real/ and fake/ folders")
    a = ap.parse_args()
    an, rows = Analyzer(), []
    for p, y in load_labeled(a.root):
        r = an.analyze(p)
        if r.status != "ok" or r.decision is None:
            print(f"  skipped {p.name}: {r.status}")
            continue
        rows.append((p.name, y, r.decision.raw_score, r.decision.label))
        print(f"  {'fake' if y else 'real'}  raw {r.decision.raw_score:.3f}  {r.decision.label:<20}{p.name[:50]}")
    for y, name in ((1, "AI-generated / fake"), (0, "real")):
        sub = [r for r in rows if r[1] == y]
        if sub:
            c = Counter(r[3] for r in sub)
            print(f"\n{name}: n={len(sub)}, median raw score {np.median([r[2] for r in sub]):.3f}, " +
                  ", ".join(f"{k}: {v}" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()
