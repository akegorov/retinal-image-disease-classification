"""Class-specific Grad-CAM for a single eye and the fine-tuned ResNet18."""

import torch
from torch import nn
from torch.nn import functional as F


class GradCAM:
    def __init__(self, model: nn.Sequential):
        backbone, head = model.eval()
        # Split after layer4. No hooks or shared per-request activations.
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.classifier = nn.Sequential(
            backbone.get_submodule("avgpool"), nn.Flatten(), head
        )

    def __call__(
        self, image: torch.Tensor, class_index: int
    ) -> tuple[torch.Tensor, float]:
        """Return a [0, 1] map at input resolution and the eye-level probability."""
        with torch.no_grad():
            features = self.features(image.unsqueeze(0))

        with torch.enable_grad():
            features.requires_grad_(True)
            logit = self.classifier(features)[0, class_index]
            (gradient,) = torch.autograd.grad(logit, features)

        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (features.detach() * weights).sum(dim=1, keepdim=True).relu()
        cam = F.interpolate(
            cam, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        peak = cam.max()
        if peak > 0:
            cam = cam / peak
        return cam[0, 0], logit.detach().sigmoid().item()
