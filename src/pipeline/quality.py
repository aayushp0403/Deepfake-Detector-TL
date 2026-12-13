import cv2
import numpy as np


def crop_quality(crops_rgb) -> dict:
    """Median Laplacian variance (blur / low-resolution) and mean luma (darkness) over 224x224 face crops."""
    sharp, luma = [], []
    for c in crops_rgb:
        g = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)
        sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
        luma.append(float(g.mean()))
    return {"sharpness": float(np.median(sharp)), "luma": float(np.median(luma))}
