import numpy as np
import torch
import torchvision

from src.explain.gradcam import GradCAM, overlay


def test_gradcam_shape_range():
    m = torchvision.models.efficientnet_b0(weights=None, num_classes=2).eval()
    cam, p = GradCAM(m, m.features[-1], 0)(torch.rand(2, 3, 224, 224))
    assert cam.shape == (2, 224, 224) and cam.min() >= 0 and cam.max() <= 1 + 1e-6 and p.shape == (2,)


def test_overlay_dtype():
    out = overlay(np.zeros((224, 224, 3), np.uint8), np.random.rand(224, 224).astype(np.float32))
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
