import src.envsetup  # noqa: F401  (must be first)
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.envsetup import CACHE
from src.explain.gradcam import GradCAM, overlay
from src.models.effnet import EfficientNetB0FFPP

SIZE = 224


def to_x(crops):
    return torch.from_numpy(np.stack(crops).astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()


def fill(crop, mask, mode):
    out = crop.copy()
    if mode == "mean":
        out[mask] = crop.reshape(-1, 3).mean(0).astype(np.uint8)
    else:                                       # heavy blur: removes detail, keeps coarse colour/layout
        out[mask] = cv2.GaussianBlur(crop, (0, 0), 12)[mask]
    return out


def cam_maps(engine, crops, bs=16):
    return np.concatenate([engine(to_x(crops[i:i + bs]))[0] for i in range(0, len(crops), bs)])


def occlusion_maps(model, crops, p_base, win=64, stride=32):
    pos = [(y, x) for y in range(0, SIZE - win + 1, stride) for x in range(0, SIZE - win + 1, stride)]
    out = []
    for c, p0 in zip(crops, p_base):
        occ = []
        for y, x in pos:
            m = np.zeros((SIZE, SIZE), bool)
            m[y:y + win, x:x + win] = True
            occ.append(fill(c, m, "mean"))
        drops = p0 - model.predict_fake_prob(occ, batch_size=len(occ))
        acc, cnt = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE))
        for (y, x), dr in zip(pos, drops):
            acc[y:y + win, x:x + win] += dr
            cnt[y:y + win, x:x + win] += 1
        m = np.clip(acc / np.maximum(cnt, 1), 0, None)
        out.append(m / (m.max() + 1e-8))
    return np.stack(out)


def top_mask(cam, q):
    m = np.zeros(cam.size, bool)
    m[np.argsort(-cam.ravel(), kind="stable")[: int(q * cam.size)]] = True
    return m.reshape(cam.shape)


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


def evaluate(model, name, maps, crops, p_sel, cids, fracs):
    passed, uniq = True, np.unique(cids)
    for mode in ("mean", "blur"):
        for q in fracs:
            rng = np.random.default_rng(0)                      # same control shifts for every method
            tops, ctrls = [], []
            for c, cam in zip(crops, maps):
                top = top_mask(cam, q)
                tops.append(fill(c, top, mode))
                for _ in range(3):
                    dy, dx = rng.integers(56, 168, 2)
                    ctrls.append(fill(c, np.roll(top, (int(dy), int(dx)), (0, 1)), mode))
            d_top = p_sel - model.predict_fake_prob(tops)
            d_ctl = p_sel - model.predict_fake_prob(ctrls).reshape(-1, 3).mean(1)
            per_clip = np.array([(d_top - d_ctl)[cids == c].mean() for c in uniq])
            lo, hi = boot_ci(per_clip)
            passed &= lo > 0
            print(f"{name:<14}{mode:<6}{q:<7.0%}{d_top.mean():>9.3f}{d_ctl.mean():>9.3f}"
                  f"{f'{per_clip.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]':>28}")
    return passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=CACHE / "bench" / "crops_effnet.npz")
    ap.add_argument("--out", type=Path, default=Path("outputs/gradcam"))
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.2, 0.4])
    ap.add_argument("--per-clip", type=int, default=5)
    a = ap.parse_args()

    d = np.load(a.npz)
    crops, clip_id, labels = d["crops"], d["clip_id"], d["labels"]
    model = EfficientNetB0FFPP(device="cpu")
    e7 = GradCAM(model.model, model.model.features[-1], model.fake_idx)        # 7x7
    e14 = GradCAM(model.model, model.model.features[5], model.fake_idx)        # 14x14
    p_all = model.predict_fake_prob(list(crops))

    fake_crop = labels[clip_id] == 1
    cand = np.flatnonzero(fake_crop & (p_all >= 0.5))
    sel = np.array([i for c in np.unique(clip_id[cand])
                    for i in cand[clip_id[cand] == c][np.argsort(-p_all[cand[clip_id[cand] == c]])][: a.per_clip]])
    print(f"{len(sel)} crops from {len(set(clip_id[sel]))} fake clips (P(fake)>=0.5, up to {a.per_clip} per clip)\n")
    cs, ps, cids = crops[sel], p_all[sel], clip_id[sel]

    maps = {"gradcam_7x7": cam_maps(e7, cs), "gradcam_14x14": cam_maps(e14, cs),
            "occlusion": occlusion_maps(model, cs, ps)}
    print(f"{'method':<14}{'fill':<6}{'area':<7}{'drop top':>9}{'drop ctl':>9}{'difference [95% CI over clips]':>28}")
    verdict = {n: evaluate(model, n, m, cs, ps, cids, a.fractions) for n, m in maps.items()}
    print("\nGATE (CI above 0 at all 6 combinations):")
    for n, ok in verdict.items():
        print(f"  {n:<14}{'PASS' if ok else 'fail'}")

    fake_i = pick_unique(sel[np.argsort(-p_all[sel])], clip_id, 4)
    rp = np.flatnonzero(~fake_crop)
    idx = fake_i + [int(rp[np.argmin(p_all[rp])]), int(rp[np.argmax(p_all[rp])])]
    g = crops[idx]
    rows = [np.hstack(list(g))]
    for mp in (cam_maps(e7, g), cam_maps(e14, g), occlusion_maps(model, g, p_all[idx])):
        rows.append(np.hstack([overlay(c, m) for c, m in zip(g, mp)]))
    a.out.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))[1].tofile(str(a.out / "explainer_grid.png"))
    print(f"\nsaved {a.out / 'explainer_grid.png'}\ncolumns: 4 fake crops, then 1 real (lowest P) and 1 real (highest P)\n"
          "rows: crop, gradcam 7x7, gradcam 14x14, occlusion")


if __name__ == "__main__":
    main()
