import src.envsetup  # noqa: F401  (must be first)
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.envsetup import CACHE
from src.explain.gradcam import GradCAM, overlay
from src.models.effnet import EfficientNetB0FFPP


def to_x(crops):
    return torch.from_numpy(np.stack(crops).astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()


def cams_for(engine, crops, bs=16):
    return np.concatenate([engine(to_x(crops[i:i + bs]))[0] for i in range(0, len(crops), bs)])


def top_mask(cam, q):
    m = np.zeros(cam.size, bool)
    m[np.argsort(-cam.ravel(), kind="stable")[: int(q * cam.size)]] = True
    return m.reshape(cam.shape)


def fill(crop, mask):
    out = crop.copy()
    out[mask] = crop.reshape(-1, 3).mean(0).astype(np.uint8)
    return out


def boot_ci(v, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)], [2.5, 97.5])


def pick_unique(order, clip_id, n):
    seen, out = set(), []
    for i in order:
        if clip_id[i] not in seen:
            seen.add(clip_id[i])
            out.append(i)
        if len(out) == n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=CACHE / "bench" / "crops_effnet.npz")
    ap.add_argument("--out", type=Path, default=Path("outputs/gradcam"))
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.2, 0.4])
    a = ap.parse_args()

    d = np.load(a.npz)
    crops, clip_id, labels = d["crops"], d["clip_id"], d["labels"]
    model = EfficientNetB0FFPP(device="cpu")
    engine = GradCAM(model.model, model.model.features[-1], model.fake_idx)
    p_all = model.predict_fake_prob(list(crops))

    fake_crop = labels[clip_id] == 1
    sel = np.flatnonzero(fake_crop & (p_all >= 0.5))
    print(f"{len(sel)} fake-labelled crops with P(fake)>=0.5 (of {int(fake_crop.sum())}), {len(set(clip_id[sel]))} clips")
    if len(sel) == 0:
        return
    cams = cams_for(engine, crops[sel])
    cids = clip_id[sel]
    uniq = np.unique(cids)

    print(f"\n{'masked area':<12}{'drop top-CAM':>14}{'drop shifted':>14}{'difference [95% CI over clips]':>34}")
    rng = np.random.default_rng(0)
    for q in a.fractions:
        mt, ms = [], []
        for c, cam in zip(crops[sel], cams):
            top = top_mask(cam, q)
            dy, dx = rng.integers(56, 168, 2)
            mt.append(fill(c, top))
            ms.append(fill(c, np.roll(top, (int(dy), int(dx)), axis=(0, 1))))
        drop_t, drop_s = p_all[sel] - model.predict_fake_prob(mt), p_all[sel] - model.predict_fake_prob(ms)
        dt = np.array([drop_t[cids == c].mean() for c in uniq])
        ds = np.array([drop_s[cids == c].mean() for c in uniq])
        lo, hi = boot_ci(dt - ds)
        print(f"{q:<12.0%}{dt.mean():>14.3f}{ds.mean():>14.3f}{f'{(dt - ds).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]':>34}")
    print("\npositive difference = masking the Grad-CAM region hurts the 'fake' score more than masking an equal-sized control region")

    fake_i = pick_unique(sel[np.argsort(-p_all[sel])], clip_id, 6)
    real_pool = np.flatnonzero(~fake_crop)
    real_i = pick_unique(real_pool[np.argsort(p_all[real_pool])], clip_id, 6)
    rows = []
    for idx in (fake_i, real_i):
        cm = cams_for(engine, crops[idx])
        rows.append(np.hstack([crops[i] for i in idx]))
        rows.append(np.hstack([overlay(crops[i], c) for i, c in zip(idx, cm)]))
    grid = cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)
    a.out.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", grid)[1].tofile(str(a.out / "gradcam_grid.png"))
    print(f"saved {a.out / 'gradcam_grid.png'} (rows: fake crops, their overlays, real crops, their overlays)")


if __name__ == "__main__":
    main()
