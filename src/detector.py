"""Frozen COCO-pretrained detector (Faster R-CNN by default): differentiable task loss and pseudo-labels.

torchvision's Faster R-CNN returns its training losses when called in train mode
with targets. Parameters are frozen, and every normalization layer is kept in
eval mode so running statistics never change; gradients still flow to the
input images, which is all the code and decoder need. `trainable=True` unfreezes
the weights (normalization statistics stay fixed) for the fine-tuned-detector
baseline.

`loss(..., weights=...)` weights every ground-truth object in the RoI-head terms
(used to up-weight objects that move during the exposure; see train.motion_weights).
"""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import detection as tvd

ARCHS = {
    "fasterrcnn_resnet50_fpn": (tvd.fasterrcnn_resnet50_fpn,
                                tvd.FasterRCNN_ResNet50_FPN_Weights),
    "fasterrcnn_resnet50_fpn_v2": (tvd.fasterrcnn_resnet50_fpn_v2,
                                   tvd.FasterRCNN_ResNet50_FPN_V2_Weights),
    # one-stage detectors, for the detector-architecture check (configs/V2_retina, V2_fcos);
    # same call convention and COCO category ids as Faster R-CNN
    "retinanet_resnet50_fpn_v2": (tvd.retinanet_resnet50_fpn_v2,
                                  tvd.RetinaNet_ResNet50_FPN_V2_Weights),
    "fcos_resnet50_fpn": (tvd.fcos_resnet50_fpn, tvd.FCOS_ResNet50_FPN_Weights),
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

    def loss(self, images, targets, weights=None):
        """images: [B, 3, H, W] in [0, 1]; targets: list of {boxes, labels}.
        weights: optional list of per-object weights [n_gt] per image; they reweight
        loss_classifier and loss_box_reg (see _weighted_roi_loss), the RPN terms stay
        unweighted. Returns (total loss, dict of detached loss terms)."""
        self.model.train()
        for m in self.model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        rh, stash, hook = getattr(self.model, "roi_heads", None), {}, None
        if weights is not None and rh is None:
            raise ValueError("per-object loss weights (loss.motion_weight) need a Faster R-CNN detector")
        if weights is not None:
            # keep what torchvision's RoI head samples and predicts, to redo its loss with weights
            select = rh.select_training_samples

            def keep_samples(proposals, tgts):
                out = select(proposals, tgts)
                stash["matched"], stash["labels"], stash["reg"] = out[1], out[2], out[3]
                return out
            rh.select_training_samples = keep_samples
            hook = rh.box_predictor.register_forward_hook(lambda m, i, o: stash.update(pred=o))
        try:
            losses = self.model(list(images), targets)
        finally:
            self.model.eval()
            if weights is not None:
                del rh.select_training_samples           # back to the class method
                hook.remove()
        self.last_roi = stash or None        # sampled proposals of the last weighted call (scripts/loss_share.py)
        if weights is not None:
            losses["loss_classifier"], losses["loss_box_reg"] = _weighted_roi_loss(
                *stash["pred"], stash["labels"], stash["reg"], stash["matched"], weights)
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


def _weighted_roi_loss(class_logits, box_regression, labels, regression_targets, matched_idxs, weights):
    """torchvision's fastrcnn_loss with one weight per sampled proposal: the weight of
    its matched ground-truth object for positives, 1 for background. Both terms are
    divided by the sum of the weights, so all-ones weights give exactly the original
    loss (mean cross-entropy; smooth-L1 summed over positives / number of proposals)."""
    w = torch.cat([torch.where(l > 0, wi.to(class_logits.dtype)[m] if len(wi) else torch.ones_like(l, dtype=class_logits.dtype),
                               torch.ones_like(l, dtype=class_logits.dtype))
                   for l, m, wi in zip(labels, matched_idxs, weights)])
    labels = torch.cat(labels)
    regression_targets = torch.cat(regression_targets)
    cls = (w * F.cross_entropy(class_logits, labels, reduction="none")).sum() / w.sum()
    pos = torch.where(labels > 0)[0]
    box_regression = box_regression.reshape(len(labels), box_regression.size(-1) // 4, 4)
    box = F.smooth_l1_loss(box_regression[pos, labels[pos]], regression_targets[pos], beta=1 / 9, reduction="none")
    return cls, (w[pos, None] * box).sum() / w.sum()
