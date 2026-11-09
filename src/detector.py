"""Frozen COCO-pretrained Faster R-CNN: differentiable task loss and pseudo-labels.

torchvision's Faster R-CNN returns its training losses when called in train mode
with targets. Parameters are frozen, and every normalization layer is kept in
eval mode so running statistics never change; gradients still flow to the
input images, which is all the code and decoder need. `trainable=True` unfreezes
the weights (normalization statistics stay fixed) for the fine-tuned-detector
baseline.
"""
import torch
from torch import nn
from torchvision.models import detection as tvd

ARCHS = {
    "fasterrcnn_resnet50_fpn": (tvd.fasterrcnn_resnet50_fpn,
                                tvd.FasterRCNN_ResNet50_FPN_Weights),
    "fasterrcnn_resnet50_fpn_v2": (tvd.fasterrcnn_resnet50_fpn_v2,
                                   tvd.FasterRCNN_ResNet50_FPN_V2_Weights),
}


class FrozenDetector(nn.Module):
    def __init__(self, arch="fasterrcnn_resnet50_fpn", pretrained=True,
                 min_size=512, max_size=1024, classes=None, trainable=False):
        """classes: COCO ids to keep in predictions (None = all)."""
        super().__init__()
        self.classes = None if classes is None else torch.as_tensor(classes)
        build, weights = ARCHS[arch]
        self.model = build(weights=weights.DEFAULT if pretrained else None,
                           weights_backbone=None, min_size=min_size, max_size=max_size)
        self.trainable = trainable
        if not trainable:
            self.model.requires_grad_(False)
        self.model.eval()

    def train(self, mode=True):
        # The wrapped detector is only ever switched to train mode inside loss().
        super().train(mode)
        self.model.eval()
        return self

    def loss(self, images, targets):
        """images: [B, 3, H, W] in [0, 1]; targets: list of {boxes, labels}.
        Returns (total loss, dict of detached loss terms)."""
        self.model.train()
        for m in self.model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        try:
            losses = self.model(list(images), targets)
        finally:
            self.model.eval()
        total = sum(losses.values())
        return total, {k: v.detach() for k, v in losses.items()}

    @torch.no_grad()
    def predict(self, images):
        out = self.model(list(images))
        if self.classes is None:
            return out
        keep = [torch.isin(d["labels"], self.classes.to(d["labels"].device)) for d in out]
        return [{k: v[m] for k, v in d.items()} for d, m in zip(out, keep)]

    @torch.no_grad()
    def pseudo_label(self, images, score_thr=0.5, classes=None):
        """Detections on sharp frames, kept as training/eval targets."""
        out = []
        for det in self.predict(images):
            keep = det["scores"] >= score_thr
            if classes is not None:     # in addition to self.classes
                keep &= torch.isin(det["labels"], torch.as_tensor(classes, device=det["labels"].device))
            out.append({"boxes": det["boxes"][keep], "labels": det["labels"][keep]})
        return out
