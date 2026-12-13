import cv2
import numpy as np

from src.pipeline.quality import crop_quality


def test_blur_and_darkness_lower_metrics():
    img = np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    q0 = crop_quality([img])
    assert crop_quality([cv2.GaussianBlur(img, (0, 0), 3)])["sharpness"] < q0["sharpness"]
    assert crop_quality([(img * 0.3).astype(np.uint8)])["luma"] < q0["luma"]
