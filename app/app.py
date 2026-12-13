import src.envsetup  # noqa: F401  (must be first)
import html
import threading

import gradio as gr
import numpy as np
from matplotlib.figure import Figure

from src.config import IMAGE_EXT, VIDEO_EXT
from src.pipeline.analyze import Analyzer

ANALYZER = Analyzer()
LOCK = threading.Lock()          # Grad-CAM hooks keep per-call state: one analysis at a time

STYLE = {
    "likely_authentic": ("#4a5568", "No signs found by this model",
                         "This model found none of the manipulation patterns it was trained on (face swaps from about 2018-2020). It cannot recognise most modern AI-generated video, and compression hides manipulations, so this is NOT evidence that the media is genuine."),
    "uncertain": ("#a15c00", "Uncertain",
                  "The model's evidence is mixed. Treat this as inconclusive."),
    "likely_manipulated": ("#b3261e", "Signs of manipulation",
                           "The model found patterns it associates with manipulated faces. This is not proof."),
}
FRIENDLY = {
    "no_face": "No usable face was found. Try a clip where one face is clearly visible for a few seconds.",
    "too_long": "This video is too long. Please upload a clip of 60 seconds or less.",
    "too_large": "This file is too large for the demo.",
    "too_small": "This media is too small (resolution) to analyse.",
    "corrupt": "This file could not be read. It may be damaged or in an unsupported format.",
    "unsupported": "This file type is not supported.",
}
LIMITS = """
**What this is.** A research prototype (EfficientNet-B0 face classifier, trained on FaceForensics++ by a third
party). It is not a forensic tool and must not be used to make decisions about people.

**Measured behaviour** (our tests; details in the repository's `docs/`):
- On a held-out set of Celeb-DF v2 clips it separates fakes from real videos only moderately (AUC 0.77, 95% CI
  0.70-0.83). With the "Uncertain" band, about 38% of those clips are left undecided, and the rest are right about
  78% of the time (95% CI 70-85%). About 1 in 7 genuine videos was still called "likely manipulated".
- **Modern AI-generated video is mostly out of scope.** The model learned from face-swap and face-reenactment
  data from about 2018-2020. Newer generators (diffusion, talking-head and avatar tools) often score as clean,
  with high confidence.
- **Compression hides fakes.** Re-encoding (JPEG, H.264, WhatsApp-like) cut the share of fakes caught from 67% to
  0-42%, while genuine videos stayed correctly labelled. Re-shared videos may look cleaner than they are.
- **Blur creates false alarms.** Blurring genuine videos made 21-42% of them look fake.
- **Dark footage:** severe low light brought accuracy down to about chance.
- **Single images get no verdict:** the model was not reliable enough on single frames.
- The explanation maps are experimental: in our faithfulness test they did not pass our pre-set bar, so they show
  what influenced the model's score, not where a video was altered.

**Not covered.** Fully AI-generated video, audio manipulation, non-face edits, and recent generation methods;
the training data covers manipulation techniques from roughly 2018-2020. We did not measure performance across skin
tones, ages, genders or lighting conditions, so do not assume it is equally accurate for everyone.

**Privacy.** The app does not save uploads, but temporary copies may exist on the server until it restarts. Do not
upload private or sensitive media.
"""


def card(color, title, body, extra=""):
    return (f'<div style="border-radius:12px;padding:16px;background:{color};color:#fff">'
            f'<div style="font-size:1.5rem;font-weight:700">{title}</div><div style="margin-top:4px">{body}</div></div>{extra}')


def verdict_html(res):
    color, title, sub = STYLE[res.decision.label]
    lo, hi, pos = res.decision.lo * 100, res.decision.hi * 100, res.decision.p_cal * 100
    bar = (f'<div style="margin-top:14px;position:relative;height:14px;border-radius:7px;background:linear-gradient(to right,'
           f'#4a5568 0%,#4a5568 {lo}%,#a15c00 {lo}%,#a15c00 {hi}%,#b3261e {hi}%,#b3261e 100%)">'
           f'<div style="position:absolute;left:calc({pos}% - 2px);top:-4px;width:4px;height:22px;background:#fff;'
           f'border:1px solid #000"></div></div>'
           f'<div style="display:flex;justify-content:space-between;font-size:.8rem;margin-top:2px">'
           f'<span>no signs found</span><span>uncertain</span><span>signs of manipulation</span></div>')
    return card(color, title, sub, bar)


def timeline_fig(res):
    t, s, sm = np.array(res.t_s), np.array(res.frame_scores), np.array(res.smoothed)
    lo, hi = res.cutoffs
    fig = Figure(figsize=(7, 3.2))
    ax = fig.subplots()
    ax.axhspan(0, lo, color="#4a5568", alpha=0.12)
    ax.axhspan(lo, hi, color="#a15c00", alpha=0.15)
    ax.axhspan(hi, 1, color="#b3261e", alpha=0.12)
    ax.plot(t, s, "o", ms=4, alpha=0.6, label="frame score")
    ax.plot(t, sm, "-", lw=2, label="smoothed (median filter)")
    ax.axhline(res.decision.raw_score, ls=":", c="k", lw=1.2, label="clip median (decides the verdict)")
    ax.set(ylim=(-0.02, 1.02), xlabel="time (s)", ylabel="raw model score", title="Frame-by-frame model score")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    return fig


def run(path):
    if not path:
        return card("#555", "Nothing to analyse", "Upload a short video of a face, then press Analyze."), None, [], ""
    with LOCK:
        res = ANALYZER.analyze(path)
    warn = "\n".join(f"- Warning: {w}" for w in res.warnings)
    secs = sum(res.timings_ms.values()) / 1e3
    if res.status != "ok":
        body = f"{FRIENDLY.get(res.status, 'This file could not be analysed.')}<br><small>{html.escape(res.message)}</small>"
        return card("#555", "Could not analyse this file", body), None, [], warn
    if res.kind == "image":
        gal = [(res.explanations[0]["crop"], "Detected face")]
        return card("#555", "No verdict for single images", html.escape(res.message)), None, gal, warn
    gal = [(e["overlay"], f"t = {e['t_s']:.1f} s, frame score {e['p']:.2f}") for e in res.explanations]
    notes = warn + f"\n\n*Analysed {len(res.frame_scores)} frames in {secs:.1f} s.*"
    return verdict_html(res), timeline_fig(res), gal, notes


with gr.Blocks(title="Deepfake detection demo") as demo:
    gr.Markdown("# Deepfake detection demo\nResearch prototype. Upload a short video (up to 60 s) in which one face is "
                "visible. The result is a **band**, not a probability, and it can be wrong. It cannot recognise most modern AI-generated video, so a no-signs result is not evidence of authenticity. Please read the limits below.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.File(label="Video or image", file_types=sorted(IMAGE_EXT | VIDEO_EXT))
            btn = gr.Button("Analyze", variant="primary")
            notes = gr.Markdown()
        with gr.Column(scale=2):
            verdict = gr.HTML()
            plot = gr.Plot(label="Frame-by-frame score")
            gallery = gr.Gallery(label="Model focus maps (experimental: what influenced the score, not where a video was altered)",
                                 columns=3)
    with gr.Accordion("Known failure modes and limits", open=False):
        gr.Markdown(LIMITS)
    btn.click(run, inp, [verdict, plot, gallery, notes])

if __name__ == "__main__":
    demo.launch()
