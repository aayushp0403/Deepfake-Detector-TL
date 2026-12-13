# Phase 4: quality-warning thresholds (blur / darkness)

Metrics on the 224x224 face crops, median over a clip's frames: sharpness = variance of the Laplacian of the grayscale crop (low for blur AND for low-resolution faces); luma = mean grayscale value. Thresholds are the 5th percentile of clean FF++ dev clips: sharpness < 7.5, luma < 78.8. Degradations are the stress-test ones (same code). Celeb-DF clean clips are an out-of-sample check of the false-flag rate.

| set | condition | clips | flagged blurry | flagged dark | median sharpness | median luma |
|---|---|---|---|---|---|---|
| FF++ dev | clean | 48 | 6% | 6% | 33 | 117 |
| FF++ dev | blur_s1.5 | 48 | 62% | 4% | 5 | 117 |
| FF++ dev | blur_s3 | 48 | 100% | 6% | 3 | 116 |
| FF++ dev | lowlight_mild | 48 | 2% | 67% | 37 | 69 |
| FF++ dev | lowlight_severe | 48 | 0% | 100% | 89 | 29 |
| Celeb-DF | clean | 200 | 38% | 16% | 9 | 96 |

Rule (fixed in advance): a flag is enabled only if it catches >= 70% of the milder bad condition (blur sigma 1.5 / severe low light) and flags <= 15% of clean Celeb-DF clips.
- blur flag: catches 62%, false-flags 38% -> disabled
- dark flag: catches 100%, false-flags 16% -> disabled

Caveat: FF++ clean clips set the thresholds (so ~5% of them are flagged by construction); sharpness reacts to resolution as well as blur, and sensor noise raises it, so noisy dark footage may not be flagged as blurry.
