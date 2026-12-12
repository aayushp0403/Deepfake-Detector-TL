import time
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from ..config import MODEL_MARGIN, MediaLimits
from ..explain.gradcam import GradCAM, overlay
from ..models.effnet import EfficientNetB0FFPP
from .aggregate import agg_median, smooth
from .decision import Decision, decide, load_calibrator
from .errors import Status
from .extract import extract_with_fallback
from .faces import MediaPipeFaceDetector, YuNetFaceDetector


@dataclass
class AnalysisResult:
    status: str
    message: str = ""
    kind: str | None = None
    decision: Decision | None = None
    t_s: list = field(default_factory=list)
    frame_scores: list = field(default_factory=list)
    smoothed: list = field(default_factory=list)
    explanations: list = field(default_factory=list)      # dicts: t_s, p, crop, overlay
    warnings: list = field(default_factory=list)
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
        self.top_k = top_k_cams

    def analyze(self, path) -> AnalysisResult:
        t0 = time.perf_counter()
        r = extract_with_fallback(path, self.primary, self.fallback, self.lim)
        t1 = time.perf_counter()
        if r.status is not Status.OK:
            return AnalysisResult(status=r.status.value, message=r.message, kind=r.kind, meta=r.meta,
                                  timings_ms={"extract": (t1 - t0) * 1e3})

        fr = [f for f in r.frames if f.crop is not None]
        crops = [f.crop for f in fr]
        scores = self.model.predict_fake_prob(crops)
        t2 = time.perf_counter()
        decision = decide(agg_median(scores), self.a, self.b)

        order = np.argsort(-scores)[: self.top_k]
        x = torch.from_numpy(np.stack([crops[i] for i in order]).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        cams, _ = self.cam(x)
        expl = [dict(t_s=fr[i].t_s, p=float(scores[i]), crop=crops[i], overlay=overlay(crops[i], c))
                for i, c in zip(order, cams)]
        t3 = time.perf_counter()

        warnings = list(r.warnings)
        if r.kind == "image":
            warnings.append("Single image: calibration was fit on video clips (median of ~16 frames), "
                            "so treat this result as indicative only.")
        elif len(crops) < 8:
            warnings.append(f"Only {len(crops)} usable frames; the result is less reliable.")
        if r.primary_coverage < 0.5 and r.kind == "video":
            warnings.append(f"The analysed face is visible in only {r.primary_coverage:.0%} of sampled frames.")

        return AnalysisResult(
            status="ok", kind=r.kind, decision=decision, t_s=[f.t_s for f in fr],
            frame_scores=scores.tolist(), smoothed=smooth(scores).tolist(), explanations=expl, warnings=warnings,
            meta=dict(r.meta), timings_ms={"extract": (t1 - t0) * 1e3, "score": (t2 - t1) * 1e3, "gradcam": (t3 - t2) * 1e3})
