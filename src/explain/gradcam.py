import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM for a torchvision EfficientNet. Target = logit of the 'fake' output index.

    Freezes the model's parameters (inference only) and takes gradients w.r.t. the target layer's activations.
    """
    def __init__(self, model, target_layer, fake_idx: int):
        self.model, self.fake_idx = model.eval(), fake_idx
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._acts, self._grads = None, None
        target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, module, inputs, output):
        self._acts = output
        if output.requires_grad:
            output.register_hook(self._on_grad)

    def _on_grad(self, grad):
        self._grads = grad

    def __call__(self, x: torch.Tensor):
        """x: (N,3,H,W) float in [0,1]. Returns (cams (N,H,W) in [0,1], p_fake (N,)) as numpy arrays."""
        self._grads = None
        x = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            logits[:, self.fake_idx].sum().backward()
        w = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self._acts.detach()).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        p = torch.softmax(logits.detach(), dim=1)[:, self.fake_idx]
        return cam.cpu().numpy(), p.cpu().numpy()


def overlay(rgb_u8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return cv2.addWeighted(rgb_u8, 1 - alpha, np.ascontiguousarray(heat), alpha, 0)
