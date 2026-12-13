import json
import time
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from ..config import MODEL_MARGIN, MediaLimits
from ..envsetup import ROOT
from ..explain.gradcam import GradCAM, overlay
from ..models.effnet import EfficientNetB0FFPP
from .aggregate import agg_median, smooth
from .decision import Decision, band_cutoffs, decide, load_calibrator
from .errors import Status
from .extract import extract_with_fallback
from .faces import MediaPipeFaceDetector, YuNetFaceDetector
from .quality import crop_quality

QUALITY_CFG = ROOT / "configs" / "quality_thresholds.json"
# Single images get NO verdict: frame-level calibration missed the pre-registered bar
# (docs/phase4_image_mode_calibration.md: accuracy-on-decided CI lower bound 69% < 70%).
IMAGE_VERDICT = False


@dataclass
class AnalysisResult:
    status: str
    message: str = ""
    kind: str | None = None
    decision: Decision | None = None
    cutoffs: tuple | None = None                           # raw-score values of the band edges
    t_s: list = field(default_factory=list)
    frame_scores: list = field(default_factory=list)
    smoothed: list = field(default_factory=list)
    explanations: list = field(default_factory=list)      # dicts: t_s, p, crop, overlay (None for images)
    warnings: list = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)


class Analyzer:
    """End-to-end: media -> face track -> Model A frame scores -> median -> calibrated band -> Grad-CAM."""
    def __init__(self, top_k_cams: int = 3):
        self.lim = replace(MediaLimits(), margin=MODEL_MARGIN["effnet_b0_ffpp"])
        self.primary, self.fallback = MediaPipeFaceDetector(self.lim), YuNetFaceDetector(self.lim)
        self.model = EfficientNetB0FFPP(device="cpu")
        self.cam = GradCAM(self.model.model, self.model.model.features[-1], self.model.fake_idx)
        self.a, self.b = load_calibrator()
        self.cutoffs = band_cutoffs(self.a, self.b)
        self.qcfg = json.loads(QUALITY_CFG.read_text()) if QUALITY_CFG.exists() else None
        self.top_k = top_k_cams

    def _quality(self, crops):
        if not self.qcfg:
            return {}, []
        q, w = crop_quality(crops), []
        if self.qcfg.get("enabled_blur") and q["sharpness"] < self.qcfg["sharpness_min"]:
            w.append("The face looks blurry or low-resolution. In our stress tests, blur made genuine videos look "
                     "fake (21-42% false alarms) and made the scores unreliable.")
        if self.qcfg.get("enabled_dark") and q["luma"] < self.qcfg["luma_min"]:
            w.append("The footage is dark. In our stress tests, severe low light pushed accuracy to near chance.")
        return q, w

    def analyze(self, path) -> AnalysisResult:
        t0 = time.perf_counter()
        r = extract_with_fallback(path, self.primary, self.fallback, self.lim)
        t1 = time.perf_counter()
        if r.status is not Status.OK:
            return AnalysisResult(status=r.status.value, message=r.message, kind=r.kind, meta=r.meta,
                                  timings_ms={"extract": (t1 - t0) * 1e3})

        crops = r.crops
        quality, qwarn = self._quality(crops)
        if r.kind == "image" and not IMAGE_VERDICT:
            return AnalysisResult(
                status="ok", kind="image", warnings=qwarn, quality=quality, meta=dict(r.meta),
                message=("Single images are not assessed. When we tested the model on single video frames, it "
                         "was right on only 74% of the frames it was confident about (95% CI 69-79%), below our "
                         "70% reliability bar, so no verdict is shown. Upload a short video instead."),
                explanations=[dict(t_s=0.0, p=None, crop=crops[0], overlay=None)],
                timings_ms={"extract": (t1 - t0) * 1e3})

        fr = [f for f in r.frames if f.crop is not None]
        scores = self.model.predict_fake_prob(crops)
        t2 = time.perf_counter()
        decision = decide(agg_median(scores), self.a, self.b)

        order = np.argsort(-scores)[: self.top_k]
        x = torch.from_numpy(np.stack([crops[i] for i in order]).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        cams, _ = self.cam(x)
        expl = [dict(t_s=fr[i].t_s, p=float(scores[i]), crop=crops[i], overlay=overlay(crops[i], c))
                for i, c in zip(order, cams)]
        t3 = time.perf_counter()

        warnings = list(r.warnings) + qwarn
        if len(crops) < 8:
            warnings.append(f"Only {len(crops)} usable frames; the result is less reliable.")
        if r.primary_coverage < 0.5:
            warnings.append(f"The analysed face is visible in only {r.primary_coverage:.0%} of sampled frames.")

        return AnalysisResult(
            status="ok", kind=r.kind, decision=decision, cutoffs=self.cutoffs, t_s=[f.t_s for f in fr],
            frame_scores=scores.tolist(), smoothed=smooth(scores).tolist(), explanations=expl, warnings=warnings,
            quality=quality, meta=dict(r.meta),
            timings_ms={"extract": (t1 - t0) * 1e3, "score": (t2 - t1) * 1e3, "gradcam": (t3 - t2) * 1e3})
