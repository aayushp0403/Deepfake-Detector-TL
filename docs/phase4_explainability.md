# Phase 4A: explainability faithfulness check (Model A)

Setup: 92 crops from 20 fake clips of the FF++ dev set (crops with P(fake) >= 0.5, up to 5 per clip). For each
method the top-q% of the heatmap is masked and the drop in P(fake) is compared with the drop from the SAME mask
shifted to 3 random locations (control). Fill = mean colour or heavy Gaussian blur (sigma 12). The difference is
averaged per clip and bootstrapped over clips (2000 resamples). Gate, fixed in advance: CI above 0 at all
6 (fill, area) combinations.

| Method | Fill | Area | Drop (top) | Drop (control) | Difference [95% CI] |
|---|---|---|---|---|---|
| Grad-CAM 7x7 | mean | 10% | 0.533 | 0.370 | +0.143 [+0.052, +0.237] |
| Grad-CAM 7x7 | mean | 20% | 0.216 | 0.328 | -0.107 [-0.203, -0.005] |
| Grad-CAM 7x7 | mean | 40% | 0.138 | 0.235 | -0.117 [-0.229, +0.014] |
| Grad-CAM 7x7 | blur | 10% | 0.460 | 0.048 | +0.404 [+0.300, +0.496] |
| Grad-CAM 7x7 | blur | 20% | 0.490 | 0.139 | +0.328 [+0.228, +0.413] |
| Grad-CAM 7x7 | blur | 40% | 0.474 | 0.302 | +0.155 [+0.080, +0.231] |
| Grad-CAM 14x14 | mean | 10% | 0.551 | 0.285 | +0.254 [+0.175, +0.342] |
| Grad-CAM 14x14 | mean | 20% | 0.520 | 0.536 | -0.020 [-0.048, +0.005] |
| Grad-CAM 14x14 | mean | 40% | 0.346 | 0.362 | +0.002 [-0.071, +0.089] |
| Grad-CAM 14x14 | blur | 10% | 0.384 | 0.056 | +0.343 [+0.228, +0.452] |
| Grad-CAM 14x14 | blur | 20% | 0.578 | 0.249 | +0.326 [+0.240, +0.413] |
| Grad-CAM 14x14 | blur | 40% | 0.471 | 0.449 | +0.020 [-0.027, +0.067] |
| Occlusion | mean | 10% | 0.688 | 0.343 | +0.326 [+0.249, +0.411] |
| Occlusion | mean | 20% | 0.364 | 0.330 | +0.051 [-0.023, +0.126] |
| Occlusion | mean | 40% | 0.157 | 0.221 | -0.063 [-0.136, +0.014] |
| Occlusion | blur | 10% | 0.266 | 0.099 | +0.135 [+0.013, +0.261] |
| Occlusion | blur | 20% | 0.454 | 0.213 | +0.236 [+0.125, +0.334] |
| Occlusion | blur | 40% | 0.509 | 0.304 | +0.199 [+0.131, +0.267] |

## Result
- No method passes the gate. Grad-CAM 7x7 and occlusion are significantly positive in 4 of 6 combinations,
  Grad-CAM 14x14 in 3 of 6.
- With blur fill, Grad-CAM 7x7 and occlusion beat the control at every area. With mean fill only the 10% area
  is consistently positive, and Grad-CAM 7x7 is significantly negative at 20%.
- Control masks alone reduce P(fake) by 0.05-0.54 on average: the model's fake score is fragile to large patches
  anywhere on the face, consistent with the stress-test results.

## Decision
The app shows Grad-CAM 7x7 as an experimental "model focus map". It does not claim to show where a manipulation
is. Occlusion maps cost 36 forward passes per frame and did not pass the gate either.

## Limitations
- One model, 20 FF++ dev clips, crops pre-selected for high fake scores.
- Mean-colour and blur fills are themselves out-of-distribution inputs; the 20%/40% mean-fill negatives are unexplained.
- 3 control placements per crop, coarse 7x7 / 14x14 maps.
