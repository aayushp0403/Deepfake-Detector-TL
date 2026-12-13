import src.envsetup  # noqa: F401  (must be first)
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.sanity_check_models import load_labeled
from src.config import MODEL_MARGIN, MediaLimits
from src.eval.degradations import CONDITIONS
from src.pipeline.extract import extract_with_fallback
from src.pipeline.faces import MediaPipeFaceDetector, YuNetFaceDetector
from src.pipeline.quality import crop_quality

CONDS = ["clean", "blur_s1.5", "blur_s3", "lowlight_mild", "lowlight_severe"]
OUT = []


def emit(s=""):
    print(s)
    OUT.append(s)


def measure(items, fn, lim, primary, fallback):
    res = []
    for p, _ in items:
        r = extract_with_fallback(p, primary, fallback, lim, frame_fn=fn)
        if r.status.value == "ok":
            res.append(crop_quality(r.crops))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=Path, default=Path("samples/labeled"))
    ap.add_argument("--celebdf", type=Path, default=Path("samples/celebdf"))
    ap.add_argument("--config", type=Path, default=Path("configs/quality_thresholds.json"))
    ap.add_argument("--doc", type=Path, default=Path("docs/phase4_quality_flags.md"))
    a = ap.parse_args()

    lim = replace(MediaLimits(), margin=MODEL_MARGIN["effnet_b0_ffpp"])
    primary, fallback = MediaPipeFaceDetector(lim), YuNetFaceDetector(lim)
    dev, cd = load_labeled(a.dev), load_labeled(a.celebdf)

    ff = {c: measure(dev, CONDITIONS[c], lim, primary, fallback) for c in CONDS}
    cdq = measure(cd, None, lim, primary, fallback)
    sharp_thr = float(np.percentile([q["sharpness"] for q in ff["clean"]], 5))
    luma_thr = float(np.percentile([q["luma"] for q in ff["clean"]], 5))

    def rate(qs, key, thr):
        return float(np.mean([q[key] < thr for q in qs]))

    emit("# Phase 4: quality-warning thresholds (blur / darkness)")
    emit()
    emit("Metrics on the 224x224 face crops, median over a clip's frames: sharpness = variance of the Laplacian of the "
         "grayscale crop (low for blur AND for low-resolution faces); luma = mean grayscale value. Thresholds are the 5th "
         f"percentile of clean FF++ dev clips: sharpness < {sharp_thr:.1f}, luma < {luma_thr:.1f}. Degradations are the "
         "stress-test ones (same code). Celeb-DF clean clips are an out-of-sample check of the false-flag rate.")
    emit()
    emit("| set | condition | clips | flagged blurry | flagged dark | median sharpness | median luma |")
    emit("|---|---|---|---|---|---|---|")
    for c in CONDS:
        qs = ff[c]
        emit(f"| FF++ dev | {c} | {len(qs)} | {rate(qs, 'sharpness', sharp_thr):.0%} | {rate(qs, 'luma', luma_thr):.0%} | "
             f"{np.median([q['sharpness'] for q in qs]):.0f} | {np.median([q['luma'] for q in qs]):.0f} |")
    emit(f"| Celeb-DF | clean | {len(cdq)} | {rate(cdq, 'sharpness', sharp_thr):.0%} | {rate(cdq, 'luma', luma_thr):.0%} | "
         f"{np.median([q['sharpness'] for q in cdq]):.0f} | {np.median([q['luma'] for q in cdq]):.0f} |")

    blur_hit, dark_hit = rate(ff["blur_s1.5"], "sharpness", sharp_thr), rate(ff["lowlight_severe"], "luma", luma_thr)
    blur_fp, dark_fp = rate(cdq, "sharpness", sharp_thr), rate(cdq, "luma", luma_thr)
    en_blur, en_dark = blur_hit >= 0.70 and blur_fp <= 0.15, dark_hit >= 0.70 and dark_fp <= 0.15
    emit()
    emit("Rule (fixed in advance): a flag is enabled only if it catches >= 70% of the milder bad condition "
         "(blur sigma 1.5 / severe low light) and flags <= 15% of clean Celeb-DF clips.")
    emit(f"- blur flag: catches {blur_hit:.0%}, false-flags {blur_fp:.0%} -> {'ENABLED' if en_blur else 'disabled'}")
    emit(f"- dark flag: catches {dark_hit:.0%}, false-flags {dark_fp:.0%} -> {'ENABLED' if en_dark else 'disabled'}")
    emit()
    emit("Caveat: FF++ clean clips set the thresholds (so ~5% of them are flagged by construction); sharpness reacts "
         "to resolution as well as blur, and sensor noise raises it, so noisy dark footage may not be flagged as blurry.")
    a.doc.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    a.config.parent.mkdir(parents=True, exist_ok=True)
    a.config.write_text(json.dumps(dict(
        sharpness_min=sharp_thr, luma_min=luma_thr, enabled_blur=bool(en_blur), enabled_dark=bool(en_dark),
        derived_from="5th percentile of clean FF++ dev clips (48 clips); checked on 200 clean Celeb-DF clips"), indent=2))
    print(f"\nconfig -> {a.config}\ndoc -> {a.doc}")


if __name__ == "__main__":
    main()
