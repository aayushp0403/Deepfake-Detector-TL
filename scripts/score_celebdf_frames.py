import src.envsetup  # noqa: F401  (must be first)
import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from scripts.sanity_check_models import load_labeled
from src.config import MODEL_MARGIN, MediaLimits
from src.models.effnet import EfficientNetB0FFPP
from src.pipeline.extract import extract_with_fallback
from src.pipeline.faces import MediaPipeFaceDetector, YuNetFaceDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("samples/celebdf"))
    ap.add_argument("--out", type=Path, default=Path("results/celebdf_frame_scores.csv"))
    a = ap.parse_args()

    lim = replace(MediaLimits(), margin=MODEL_MARGIN["effnet_b0_ffpp"])
    primary, fallback, model = MediaPipeFaceDetector(lim), YuNetFaceDetector(lim), EfficientNetB0FFPP()
    items, rows = load_labeled(a.root), []
    for i, (p, y) in enumerate(items):
        r = extract_with_fallback(p, primary, fallback, lim)
        if r.status.value == "ok":
            fr = [f for f in r.frames if f.crop is not None]
            s = model.predict_fake_prob([f.crop for f in fr])
            rows += [dict(clip=p.name, label=y, frame_idx=f.index, score=float(v)) for f, v in zip(fr, s)]
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(items)}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"{len(rows)} frames from {len({r['clip'] for r in rows})} clips -> {a.out}")


if __name__ == "__main__":
    main()
