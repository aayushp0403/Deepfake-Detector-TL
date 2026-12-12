# Phase 4: calibration for single frames (image mode), Celeb-DF v2, Model A

3180 frames from 200 clips. Platt scaling on logit(frame score); out-of-fold (5-fold GroupKFold by approximate identity); 95% CIs are cluster bootstraps over clips (500 resamples).

Per-frame AUC: 0.71 [0.66, 0.76]

| | Brier [95% CI] |
|---|---|
| raw frame score | 0.284 [0.249, 0.318] |
| Platt, out-of-fold | 0.219 [0.203, 0.234] |

| band | frames decided | accuracy on decided [95% CI] |
|---|---|---|
| [0.5, 0.5] | 100% [100%, 100%] | 65% [61%, 69%] |
| [0.35, 0.65] | 44% [41%, 47%] | 74% [69%, 79%] |
| [0.25, 0.75] | 20% [17%, 23%] | 80% [73%, 86%] |
| [0.15, 0.85] | 3% [2%, 4%] | 83% [70%, 92%] |

Image-mode rule (fixed in advance): accuracy-on-decided CI lower bound >= 70% at [0.35, 0.65] -> NOT ASSESSED (images get no verdict).

## Caveats
- Frames come from Celeb-DF videos, not camera photos; a pass would not validate real photographs.
- The 50/50 subset prior is not real-world prevalence; calibrated values are not probabilities of being fake.
- Identity groups are parsed from filenames and are approximate.
