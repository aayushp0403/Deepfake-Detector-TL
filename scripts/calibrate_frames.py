import src.envsetup  # noqa: F401  (must be first)
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from scripts.calibrate_uncertain import apply_platt, fit_platt, identity

OUT = []


def emit(s=""):
    print(s)
    OUT.append(s)


def cluster_boot(fn, clip_idx, n=500, seed=0):
    """Bootstrap over clips (frames within a clip are correlated). clip_idx: list of frame-index arrays."""
    rng, v = np.random.default_rng(seed), []
    for _ in range(n):
        v.append(fn(np.concatenate([clip_idx[i] for i in rng.integers(0, len(clip_idx), len(clip_idx))])))
    return np.nanpercentile(v, [2.5, 97.5])


def band_acc(y, p, lo, hi):
    dec = np.where(p >= hi, 1, np.where(p <= lo, 0, -1))
    m = dec >= 0
    return float(m.mean()), (float((dec[m] == y[m]).mean()) if m.any() else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=Path("results/celebdf_frame_scores.csv"))
    ap.add_argument("--doc", type=Path, default=Path("docs/phase4_image_mode_calibration.md"))
    ap.add_argument("--config", type=Path, default=Path("configs/calibration_effnet_b0_celebdf_frame.json"))
    a = ap.parse_args()

    df = pd.read_csv(a.scores)
    s, y = df["score"].to_numpy(), df["label"].to_numpy()
    clips, inv = np.unique(df["clip"].to_numpy(), return_inverse=True)
    clip_idx = [np.flatnonzero(inv == i) for i in range(len(clips))]
    groups = np.array([identity(c) for c in clips])[inv]

    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(s, y, groups):
        pa, pb = fit_platt(s[tr], y[tr])
        p[te] = apply_platt(s[te], pa, pb)

    def auc(ix):
        return roc_auc_score(y[ix], s[ix]) if len(set(y[ix].tolist())) == 2 else np.nan

    def brier(arr):
        return lambda ix: float(np.mean((arr[ix] - y[ix]) ** 2))

    allix = np.arange(len(y))
    emit("# Phase 4: calibration for single frames (image mode), Celeb-DF v2, Model A")
    emit()
    emit(f"{len(df)} frames from {len(clips)} clips. Platt scaling on logit(frame score); out-of-fold (5-fold "
         "GroupKFold by approximate identity); 95% CIs are cluster bootstraps over clips (500 resamples).")
    emit()
    lo, hi = cluster_boot(auc, clip_idx)
    emit(f"Per-frame AUC: {auc(allix):.2f} [{lo:.2f}, {hi:.2f}]")
    emit()
    emit("| | Brier [95% CI] |")
    emit("|---|---|")
    for name, arr in (("raw frame score", s), ("Platt, out-of-fold", p)):
        lo, hi = cluster_boot(brier(arr), clip_idx)
        emit(f"| {name} | {brier(arr)(allix):.3f} [{lo:.3f}, {hi:.3f}] |")
    emit()
    emit("| band | frames decided | accuracy on decided [95% CI] |")
    emit("|---|---|---|")
    gate = None
    for blo, bhi in ((0.5, 0.5), (0.35, 0.65), (0.25, 0.75), (0.15, 0.85)):
        cov, acc = band_acc(y, p, blo, bhi)
        clo, chi = cluster_boot(lambda ix: band_acc(y[ix], p[ix], blo, bhi)[0], clip_idx)
        alo, ahi = cluster_boot(lambda ix: band_acc(y[ix], p[ix], blo, bhi)[1], clip_idx)
        emit(f"| [{blo}, {bhi}] | {cov:.0%} [{clo:.0%}, {chi:.0%}] | {acc:.0%} [{alo:.0%}, {ahi:.0%}] |")
        if (blo, bhi) == (0.35, 0.65):
            gate = alo
    verdict = "VERDICT ALLOWED" if gate is not None and gate >= 0.70 else "NOT ASSESSED (images get no verdict)"
    emit()
    emit(f"Image-mode rule (fixed in advance): accuracy-on-decided CI lower bound >= 70% at [0.35, 0.65] -> {verdict}.")
    emit()
    emit("## Caveats")
    emit("- Frames come from Celeb-DF videos, not camera photos; a pass would not validate real photographs.")
    emit("- The 50/50 subset prior is not real-world prevalence; calibrated values are not probabilities of being fake.")
    emit("- Identity groups are parsed from filenames and are approximate.")
    a.doc.write_text("\n".join(OUT) + "\n", encoding="utf-8")

    ca, cb = fit_platt(s, y)
    a.config.parent.mkdir(parents=True, exist_ok=True)
    a.config.write_text(json.dumps(dict(model="effnet_b0_ffpp", method="platt on logit(single-frame score)", a=ca, b=cb,
                                        n_frames=int(len(y)), n_clips=int(len(clips)),
                                        prior="balanced 50/50 Celeb-DF subset",
                                        fit_on="Celeb-DF v2 official-test subset frames"), indent=2))
    print(f"\nframe calibrator a={ca:.3f}, b={cb:.3f} -> {a.config}\ndoc -> {a.doc}")


if __name__ == "__main__":
    main()
