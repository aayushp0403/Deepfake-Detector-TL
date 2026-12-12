import src.envsetup  # noqa: F401  (must be first)
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

EPS = 1e-4
OUT = []


def emit(s=""):
    print(s)
    OUT.append(s)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def identity(clip: str) -> str:
    """Approximate identity group from Celeb-DF filenames (leakage-aware CV). YouTube-real clips: own group."""
    src, name = clip.split("__", 1)
    stem = name.rsplit(".", 1)[0]
    return stem.split("_")[0] if src in ("Celeb-real", "Celeb-synthesis") else f"yt_{stem}"


def ece(y, p, bins=5):
    chunks = [c for c in np.array_split(np.argsort(p), bins) if len(c)]
    return float(sum(len(c) / len(y) * abs(y[c].mean() - p[c].mean()) for c in chunks))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def boot_ci(fn, y, p, n=1000, seed=0):
    rng, v = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(fn(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def fit_platt(s, y):
    lr = LogisticRegression(C=np.inf, max_iter=1000).fit(logit(s)[:, None], y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt(s, a, b):
    return 1 / (1 + np.exp(-(a * logit(s) + b)))


def reliability(ax, y, p, title, bins=5):
    chunks = [c for c in np.array_split(np.argsort(p), bins) if len(c)]
    ax.plot([0, 1], [0, 1], "--", c="gray", lw=1)
    ax.plot([p[c].mean() for c in chunks], [y[c].mean() for c in chunks], "o-")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="mean predicted P(fake)", ylabel="observed fake rate", title=title)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=Path("results/zero_shot_scores.csv"))
    ap.add_argument("--model", default="effnet_b0_ffpp")
    ap.add_argument("--plot", type=Path, default=Path("docs/calibration_celebdf_effnet.png"))
    ap.add_argument("--doc", type=Path, default=Path("docs/phase3c_calibration.md"))
    ap.add_argument("--config", type=Path, default=Path("configs/calibration_effnet_b0_celebdf.json"))
    a = ap.parse_args()

    df = pd.read_csv(a.scores)
    d = df[(df["model"] == a.model) & (df["set"] == "celebdf") & (df["status"] == "ok")].reset_index(drop=True)
    s, y, groups = d["score"].to_numpy(), d["label"].to_numpy(), d["clip"].map(identity).to_numpy()

    p_cal = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(s, y, groups):
        pa, pb = fit_platt(s[tr], y[tr])
        p_cal[te] = apply_platt(s[te], pa, pb)

    emit("# Phase 3C: calibration and the Uncertain band (Celeb-DF v2, Model A)")
    emit()
    emit(f"{len(d)} clips ({int(y.sum())} fake, {len(d) - int(y.sum())} real), {len(set(groups))} approximate identity "
         "groups. Platt scaling = logistic regression on logit(clip median score). All numbers are out-of-fold "
         "(5-fold GroupKFold) unless marked raw.")
    emit()
    emit("| | ECE (5 equal-mass bins) | Brier [95% CI] |")
    emit("|---|---|---|")
    for name, p in (("raw score", s), ("Platt, out-of-fold", p_cal)):
        lo, hi = boot_ci(brier, y, p)
        emit(f"| {name} | {ece(y, p):.3f} | {brier(y, p):.3f} [{lo:.3f}, {hi:.3f}] |")
    emit()
    emit(f"Reference: always predicting 0.5 gives Brier 0.250. Calibrated values span {p_cal.min():.2f} to {p_cal.max():.2f}.")
    emit()
    emit("| band (uncertain inside) | decided clips | accuracy on decided [95% Wilson CI] | fakes decided real | reals decided fake |")
    emit("|---|---|---|---|---|")
    for lo, hi in ((0.5, 0.5), (0.35, 0.65), (0.25, 0.75), (0.15, 0.85)):
        dec = np.where(p_cal >= hi, 1, np.where(p_cal <= lo, 0, -1))
        m = dec >= 0
        k, n = int((dec[m] == y[m]).sum()), int(m.sum())
        wl, wh = wilson(k, n)
        fr = ((dec == 0) & (y == 1)).sum() / (y == 1).sum()
        rf = ((dec == 1) & (y == 0)).sum() / (y == 0).sum()
        emit(f"| [{lo}, {hi}] | {n}/{len(y)} ({n / len(y):.0%}) | {k / n:.0%} [{wl:.0%}, {wh:.0%}] | {fr:.0%} | {rf:.0%} |")
    emit()
    emit("| coverage (most confident first) | accuracy [95% Wilson CI] |")
    emit("|---|---|")
    order = np.argsort(-np.abs(p_cal - 0.5))
    for cov in (1.0, 0.8, 0.6, 0.4, 0.2):
        idx = order[: max(1, int(round(cov * len(y))))]
        k = int(((p_cal[idx] >= 0.5) == (y[idx] == 1)).sum())
        wl, wh = wilson(k, len(idx))
        emit(f"| {cov:.0%} ({len(idx)} clips) | {k / len(idx):.0%} [{wl:.0%}, {wh:.0%}] |")
    top = order[: max(1, int(round(0.2 * len(y))))]
    wrong = int(((p_cal[top] >= 0.5) != (y[top] == 1)).sum())
    emit()
    emit(f"Errors among the most confident 20% of clips: {wrong} of {len(top)}.")
    emit()
    emit("## Caveats")
    emit("- Calibration was fit and evaluated on Celeb-DF only (a sample of its official test list); it is not valid for other data.")
    emit("- The subset is 50% fake, so the calibrated value is NOT the probability that an arbitrary uploaded video is fake.")
    emit("- Identity groups are parsed from filenames and are approximate; leftover leakage would make the numbers optimistic.")
    emit("- 5-bin ECE on 200 clips is noisy; Brier and the reliability plot are the more stable summaries.")
    emit("- The four bands were fixed in advance and not tuned.")

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    reliability(ax[0], y, s, "raw score")
    reliability(ax[1], y, p_cal, "Platt, out-of-fold")
    a.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.plot, dpi=130)
    a.doc.write_text("\n".join(OUT) + "\n", encoding="utf-8")

    ca, cb = fit_platt(s, y)
    a.config.parent.mkdir(parents=True, exist_ok=True)
    a.config.write_text(json.dumps(dict(
        model=a.model, method="platt on logit(clip median score)", a=ca, b=cb, n_clips=int(len(y)),
        prior="balanced 50/50 Celeb-DF subset (not real-world prevalence)",
        fit_on="Celeb-DF v2 official-test subset (100 real, 100 fake); valid for similar data only"), indent=2))
    print(f"\nfinal calibrator: a={ca:.3f}, b={cb:.3f} -> {a.config}\nplot -> {a.plot}\ndoc -> {a.doc}")


if __name__ == "__main__":
    main()
