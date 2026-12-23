"""SlideSIF window model. The semantic encoder and decoder stay frozen."""

from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.block import Proto, Proto26
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import nms, ops


def normalize(rgb, valid):
    # Corresponding 1 m pixels average a 2 by 2 block of valid 0.5 m pixels.
    good = valid[:, None].float()
    weight = F.avg_pool2d(good, 2)
    valid1 = weight > 0
    a = F.avg_pool2d(rgb.float() * good, 2) / weight.clamp_min(0.25)
    lo = a.masked_fill(~valid1, 2.0).amin((-2, -1), keepdim=True)
    hi = a.masked_fill(~valid1, -1.0).amax((-2, -1), keepdim=True)
    a = torch.where(valid1, (a - lo) / (hi - lo).clamp_min(1e-6), 0.0)
    mean = a.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = a.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (a - mean) / std, valid1


def align_context(value, target_shape, stride, origin=0.5):
    """Map center of a YOLO P3 cell in nominal grid units to encoder feature coordinates."""
    h, w = value.shape[-2:]
    y, x = target_shape
    sy = (
        torch.arange(y, device=value.device, dtype=torch.float32) * 4 + 0.25 - origin
    ) / stride
    sx = (
        torch.arange(x, device=value.device, dtype=torch.float32) * 4 + 0.25 - origin
    ) / stride
    yy, xx = torch.meshgrid((2 * sy + 1) / h - 1, (2 * sx + 1) / w - 1, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).expand(len(value), -1, -1, -1)
    return F.grid_sample(value.float(), grid, align_corners=False, padding_mode="zeros")


class DomainPrototype(Proto26):
    def forward(self, levels, return_semseg=True):
        feature = levels[0]
        for level, project in zip(levels[1:], self.feat_refine, strict=True):
            feature = feature + F.interpolate(
                project(level), size=feature.shape[-2:], mode="nearest"
            )
        initial = Proto.forward(self, self.feat_fuse(feature))

        inputs, logit, support = self.context
        n = feature.shape[-2:]
        mid = self.reduce1(align_context(inputs[0], n, 4))
        coarse = self.reduce2(align_context(inputs[1], n, 8))
        g = align_context(logit, n, 1).sigmoid()
        a = F.silu(self.mix(torch.cat([feature, mid, coarse], dim=1)))
        b = self.spatial(a)
        edge = (g - F.avg_pool2d(g, 3, 1, 1, count_include_pad=False)).abs()
        combined = a * (0.5 + g) + b * (0.5 + 4 * edge)
        delta = self.correct(F.silu(combined))
        delta = F.interpolate(
            delta, size=initial.shape[-2:], mode="bilinear", align_corners=False
        )
        support = F.interpolate(
            support.float(), size=initial.shape[-2:], mode="nearest"
        )
        return initial + delta * support


def detector():
    model = SegmentationModel("yolo26s-seg.yaml", nc=1, verbose=False)
    model.model[-1].max_det = 90
    proto = model.model[-1].proto
    assert type(proto) is Proto26
    proto.__class__ = DomainPrototype
    proto.context = None
    ch = proto.feat_fuse.conv.in_channels
    proto.reduce1 = nn.Conv2d(64, 16, 1)
    proto.reduce2 = nn.Conv2d(128, 16, 1)
    proto.mix = nn.Conv2d(ch + 32, 32, 1)
    proto.spatial = nn.Conv2d(32, 32, 3, padding=1, groups=32)
    proto.correct = nn.Conv2d(32, proto.cv3.conv.out_channels, 1)
    return model


class SlideSIF(nn.Module):
    def __init__(self, semantic_model):
        super().__init__()
        self.detector = detector()
        self.domain = semantic_model.eval().requires_grad_(False)

    def prepare(self, x, valid):
        image, good = normalize(x, valid)
        features = self.domain.encoder(image)
        y = self.domain.decoder(features, image.shape[-2:])
        logit = (y[:, 1] - y[:, 0]).float()[:, None]
        return tuple(features[1:3]), logit, good

    def forward(self, x, valid):
        p = self.detector.model[-1].proto
        p.context = self.prepare(x, valid)
        try:
            return self.detector(x), p.context[1]
        finally:
            p.context = None


def checked(path, digest):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected checkpoint: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def load(semantic_path, device="cuda"):
    # Import the official architecture from the separate LSDetector checkout.
    from lsd_app.models.model_repository.LSDFormer.model import LSDFormer

    with torch.serialization.safe_globals(
        [
            np._core.multiarray.scalar,
            np.dtype,
            np.dtypes.Float64DType,
            np.dtypes.Float32DType,
            np.dtypes.Int64DType,
        ]
    ):
        state = checked(
            semantic_path,
            "26d3aeb2f69acc7f5404b896f2e6abde142836dce300ab630f4feec67c5a2a2b",
        )
    net = SlideSIF(LSDFormer(num_classes=2, in_chans=3))
    net.domain.load_state_dict(state["model_state_dict"], strict=True)
    ckpt = checked(
        Path(__file__).parent / "weights" / "SlideSIF.pt",
        "69303745625be000144ed4e16cc971fdb336c7802e3df90e32e151c83700a45b",
    )
    net.detector.load_state_dict(ckpt["detector"], strict=True)
    return net.to(device).eval()


def native_output(raw, shape):
    boxes, prototypes = raw[0]
    values = nms.non_max_suppression(boxes, 0.1, 0.70, max_det=90, nc=1, end2end=True)
    output = []
    for box, masks in zip(values, prototypes, strict=True):
        if len(box):
            masks = ops.process_mask_native(masks, box[:, 6:], box[:, :4], shape)
            keep = masks.amax((-1, -2)) > 0
            output.append((box[keep, :6], masks[keep]))
        else:
            output.append(
                (
                    box[:, :6],
                    torch.empty((0, *shape), device=box.device, dtype=torch.uint8),
                )
            )
    return output
