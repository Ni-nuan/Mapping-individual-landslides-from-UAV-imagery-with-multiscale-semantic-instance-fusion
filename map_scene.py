"""Generate a 5 m scene inventory from projected 0.5 m RGB imagery."""

from pathlib import Path
import argparse
from itertools import batched
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from inventory import reconstruct
from network import load, native_output
from stitch import proposal, merge, project


def iter_windows(width, height, size, stride):
    for y in range(0, height, stride):
        for x in range(0, width, stride):
            yield y, x, min(size, height - y), min(size, width - x)


def blocks(rgb, valid, size, stride):
    for y, x, h, w in iter_windows(valid.shape[1], valid.shape[0], size, stride):
        v = valid[y : y + h, x : x + w]
        if not v.any():
            continue
        im = np.zeros((3, size, size), "uint8")
        good = np.zeros((size, size), bool)
        im[:, :h, :w] = rgb[:, y : y + h, x : x + w]
        good[:h, :w] = v
        yield (y, x, h, w), im, good


def accumulate_semantic(total, weights, prob, tile, valid):
    y, x, h, w = tile
    ys = (
        np.arange(max(0, (y - 5 + 9) // 10), min(len(total), (y + h - 1 - 5) // 10 + 1))
        * 10
        + 5
        - y
    )
    xs = (
        np.arange(
            max(0, (x - 5 + 9) // 10), min(total.shape[1], (x + w - 1 - 5) // 10 + 1)
        )
        * 10
        + 5
        - x
    )
    if not len(ys) or not len(xs):
        return
    mx, my = np.meshgrid(
        xs.astype("float32") * 0.5 - 0.5, ys.astype("float32") * 0.5 - 0.5
    )
    values = cv2.remap(prob, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dy = np.minimum(ys, h - ys)
    dx = np.minimum(xs, w - xs)
    factor = np.minimum(1, np.minimum(dy[:, None], dx[None, :]) / 96).astype("float32")
    factor *= valid[np.ix_(ys, xs)]
    loc = np.ix_((ys + y - 5) // 10, (xs + x - 5) // 10)
    total[loc] += values * factor
    weights[loc] += factor


@torch.inference_mode()
def base(net, image, support, valid5):
    items = []
    fields = []
    for flip in (False, True):
        total = np.zeros(valid5.shape, "float32")
        weight = np.zeros_like(total)
        for batch in batched(blocks(image, support, 640, 384), 4):
            x = (
                torch.from_numpy(np.stack([b for _, b, _ in batch])).cuda().float()
                / 255
            )
            v = torch.from_numpy(np.stack([c for _, _, c in batch])).cuda()
            if flip:
                _, logits, _ = net.prepare(x.flip(-1), v.flip(-1))
                prob = logits.sigmoid().flip(-1)
            else:
                raw, logits = net(x, v)
                prob = logits.sigmoid()
                for (tile, _, good), (boxes, masks) in zip(
                    batch, native_output(raw, (640, 640)), strict=True
                ):
                    for mask, box in zip(
                        masks.cpu().numpy(), boxes.cpu().numpy(), strict=True
                    ):
                        rows, cols = np.nonzero(mask.astype(bool) & good)
                        item = proposal(*tile, rows, cols, box[4], support.shape)
                        if item is not None:
                            items.append(item)
            for (tile, _, good), p in zip(batch, prob[:, 0].cpu().numpy(), strict=True):
                accumulate_semantic(total, weight, p, tile, good)
        fields.append(
            np.divide(
                total, weight, out=np.zeros_like(total), where=(weight > 0) & valid5
            )
        )
    labels, _, _ = merge(items, support, 0.38, 0.4)
    native = project(labels, valid5, 0.5)
    sem = np.float32(0.55) * fields[0] + np.float32(0.45) * fields[1]
    return native, sem


@torch.inference_mode()
def multiscale(net, image, support, folder):
    H, W = support.shape
    for k in (5, 8, 10, 16):
        name = folder / f"view_{k}.npz"
        shape = (W // 10 * k, H // 10 * k)
        if k != 10:
            im = np.stack(
                [
                    cv2.resize(
                        x,
                        shape,
                        interpolation=cv2.INTER_AREA if k < 10 else cv2.INTER_LINEAR,
                    )
                    for x in image
                ]
            )
            valid = (
                cv2.resize(
                    support.astype("uint8"),
                    shape,
                    interpolation=cv2.INTER_NEAREST_EXACT,
                )
                > 0
            )
        else:
            im, valid = image, support
        pts = []
        votes = []
        info = []
        sem = np.zeros((H // 10, W // 10))
        ws = np.zeros_like(sem)
        stride = (360 // k) * k
        for batch in batched(blocks(im, valid, 640, stride), 3):
            x = (
                torch.from_numpy(np.stack([b for a, b, c in batch])).cuda().float()
                / 255
            )
            v = torch.from_numpy(np.stack([c for a, b, c in batch])).cuda()
            for j, axes in enumerate([(), (-1,), (-2,), (-1, -2)]):
                raw, logits = net(x.flip(axes), v.flip(axes))
                prob = logits.sigmoid().flip(axes)[:, 0].cpu().numpy()
                for ((y, x0, h, w), _, good), (boxes, masks), p in zip(
                    batch, native_output(raw, (640, 640)), prob
                ):
                    # Sample centers on the common scene grid, including irregular last windows.
                    a, b = (y + k - 1) // k, (x0 + k - 1) // k
                    c, d = (y + h) // k, (x0 + w) // k
                    yy = ((np.arange(a, c) + 0.5) * k - y) / 2 - 0.5
                    xx = ((np.arange(b, d) + 0.5) * k - x0) / 2 - 0.5
                    wt = np.outer(
                        np.clip(np.minimum(yy, 319 - yy) / 48, 0.02, 1),
                        np.clip(np.minimum(xx, 319 - xx) / 48, 0.02, 1),
                    )
                    sm = cv2.remap(
                        p,
                        *np.meshgrid(xx.astype("f"), yy.astype("f")),
                        cv2.INTER_LINEAR,
                    )
                    sem[a:c, b:d] += sm * wt
                    ws[a:c, b:d] += wt
                    if not len(boxes):
                        continue
                    crop = masks.flip(axes).float() * torch.as_tensor(
                        good, device="cuda"
                    )
                    frac = (
                        F.avg_pool2d(
                            crop[:, a * k - y : c * k - y, b * k - x0 : d * k - x0],
                            k,
                            k,
                        )
                        .cpu()
                        .numpy()
                    )
                    for arr, conf in zip(frac, boxes[:, 4].cpu().numpy()):
                        iy, ix = np.nonzero(arr > 0.04)
                        if not len(iy):
                            continue
                        ids = (iy + a) * (W // 10) + ix + b
                        edge = min(
                            iy.min(),
                            ix.min(),
                            c - a - 1 - iy.max(),
                            d - b - 1 - ix.max(),
                        )
                        pts.append(ids.astype("i"))
                        votes.append(arr[iy, ix].astype("f"))
                        info.append((len(ids), conf, j, edge))

        np.savez_compressed(
            name,
            info=np.asarray(info, dtype="float64").reshape(-1, 4),
            ids=np.concatenate(pts) if pts else np.empty(0, "i"),
            frac=np.concatenate(votes) if votes else np.empty(0, "f"),
            sem=(sem / np.maximum(ws, 1e-7)).astype("f"),
        )


def main():
    import rasterio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rgb", type=Path)
    parser.add_argument("ls77k", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with rasterio.open(args.rgb) as ds:
        t = ds.transform
        if not (
            ds.crs
            and ds.crs.is_projected
            and ds.crs.linear_units_factor[1] == 1
            and (t.a, t.b, t.d, t.e) == (0.5, 0, 0, -0.5)
            and ds.width % 10 == ds.height % 10 == 0
            and ds.count >= 3
            and ds.dtypes[:3] == ("uint8",) * 3
        ):
            raise ValueError(
                "Expected north-up 0.5 m RGB uint8 with dimensions divisible by 10"
            )
        image = ds.read([1, 2, 3])
        support = ds.dataset_mask() > 0
        crs = ds.crs
    h, w = support.shape
    image[:, ~support] = 0
    valid1 = support.reshape(h // 2, 2, w // 2, 2).any((1, 3))
    valid5 = valid1.reshape(h // 10, 5, w // 10, 5).mean((1, 3)) >= 0.8
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    net = load(args.ls77k)
    native, p = base(net, image, support, valid5)
    np.savez_compressed(folder / "base.npz", native=native, probability=p, valid=valid5)
    multiscale(net, image, support, folder)
    z, q = reconstruct(folder)
    with rasterio.open(
        folder / "labels.tif",
        "w",
        driver="GTiff",
        width=w // 10,
        height=h // 10,
        count=1,
        crs=crs,
        transform=t * t.scale(10),
        dtype="int32",
        compress="deflate",
        nodata=-1,
    ) as dst:
        dst.write(np.where(valid5, z, -1).astype("int32"), 1)
    np.savetxt(
        folder / "objects.csv",
        np.column_stack([np.arange(1, len(q)), np.bincount(z.ravel())[1:] * 25, q[1:]]),
        delimiter=",",
        header="id,area_m2,support",
        comments="",
        fmt=["%d", "%d", "%.17g"],
    )


if __name__ == "__main__":
    main()
