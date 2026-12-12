# Phase 3C: calibration and the Uncertain band (Celeb-DF v2, Model A)

200 clips (100 fake, 100 real), 86 approximate identity groups. Platt scaling = logistic regression on logit(clip median score). All numbers are out-of-fold (5-fold GroupKFold) unless marked raw.

| | ECE (5 equal-mass bins) | Brier [95% CI] |
|---|---|---|
| raw score | 0.170 | 0.233 [0.191, 0.276] |
| Platt, out-of-fold | 0.023 | 0.197 [0.172, 0.223] |

Reference: always predicting 0.5 gives Brier 0.250. Calibrated values span 0.04 to 0.96.

| band (uncertain inside) | decided clips | accuracy on decided [95% Wilson CI] | fakes decided real | reals decided fake |
|---|---|---|---|---|
| [0.5, 0.5] | 200/200 (100%) | 68% [62%, 75%] | 28% | 35% |
| [0.35, 0.65] | 125/200 (62%) | 78% [70%, 85%] | 12% | 15% |
| [0.25, 0.75] | 78/200 (39%) | 81% [71%, 88%] | 7% | 8% |
| [0.15, 0.85] | 35/200 (18%) | 91% [78%, 97%] | 1% | 2% |

| coverage (most confident first) | accuracy [95% Wilson CI] |
|---|---|
| 100% (200 clips) | 68% [62%, 75%] |
| 80% (160 clips) | 74% [67%, 81%] |
| 60% (120 clips) | 79% [71%, 85%] |
| 40% (80 clips) | 81% [71%, 88%] |
| 20% (40 clips) | 85% [71%, 93%] |

Errors among the most confident 20% of clips: 6 of 40.

## Caveats
- Calibration was fit and evaluated on Celeb-DF only (a sample of its official test list); it is not valid for other data.
- The subset is 50% fake, so the calibrated value is NOT the probability that an arbitrary uploaded video is fake.
- Identity groups are parsed from filenames and are approximate; leftover leakage would make the numbers optimistic.
- 5-bin ECE on 200 clips is noisy; Brier and the reliability plot are the more stable summaries.
- The four bands were fixed in advance and not tuned.
