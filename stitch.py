"""Associate native masks across overlapping image windows."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from shapely import STRtree, box


@dataclass
class Proposal:
    tile: tuple
    box: tuple
    pixels: np.ndarray
    confidence: float


def proposal(y, x, height, width, rows, cols, score, shape):
    if len(rows) < 4:
        return None
    yy, xx = rows + y, cols + x
    return Proposal(
        (y, x, height, width),
        (int(yy.min()), int(xx.min()), int(yy.max() + 1), int(xx.max() + 1)),
        (yy.astype("int64") * shape[1] + xx),
        float(score),
    )


def links(props, shape, threshold):
    if not props:
        return []
    rect = box(
        [p.box[1] for p in props],
        [p.box[0] for p in props],
        [p.box[3] for p in props],
        [p.box[2] for p in props],
    )
    ind = STRtree(rect).query(rect, predicate="intersects").T
    w = shape[1]

    @lru_cache(maxsize=16384)
    def inset(i, ybeg, xbeg, yend, xend):
        p = props[i].pixels
        a, b = np.searchsorted(p, (ybeg * w, yend * w))
        ys = p[a:b]
        x = ys % w
        return ys[(x >= xbeg) & (x < xend)]

    chosen = []
    for i, j in ind:
        if i >= j or props[i].tile[:2] == props[j].tile[:2]:
            continue
        a, b = props[i], props[j]
        y1, x1, h1, w1 = a.tile
        y2, x2, h2, w2 = b.tile
        yend, xend = min(y1 + h1, y2 + h2), min(x1 + w1, x2 + w2)
        ybeg, xbeg = max(y1, y2), max(x1, x2)
        if ybeg >= yend or xbeg >= xend:
            continue
        ap, bp = (inset(int(k), ybeg, xbeg, yend, xend) for k in (i, j))
        if min(len(ap), len(bp)) < 4:
            continue
        if min(len(ap), len(bp)) < threshold * max(len(ap), len(bp)):
            continue
        n = np.intersect1d(ap, bp, assume_unique=True).size
        iou = n / (len(ap) + len(bp) - n)
        if iou >= threshold and n >= min(
            12, max(4, int(0.08 * min(len(a.pixels), len(b.pixels))))
        ):
            chosen.append((iou, min(a.confidence, b.confidence), int(i), int(j)))
    return sorted(chosen, key=lambda k: (-k[0], -k[1], k[2], k[3]))


def merge(props, valid, conf, threshold=0.4, method="vote", prepared=None):
    keep = [i for i, p in enumerate(props) if p.confidence >= conf]
    props = [props[i] for i in keep]
    h, w = valid.shape
    if not props:
        return (
            np.zeros(valid.shape, "int32"),
            np.zeros(1, "float32"),
            dict(proposals=0, groups=0, links=0, conflict_pixels=0),
        )
    parent = np.arange(len(props))
    sources = [{p.tile[:2]} for p in props]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    accepted = 0
    if method != "raw":
        remap = {k: i for i, k in enumerate(keep)}
        candidates = (
            links(props, valid.shape, threshold)
            if prepared is None
            else (
                (q, mc, remap[i], remap[j])
                for q, mc, i, j in prepared
                if q >= threshold and mc >= conf
            )
        )
        for _, _, i, j in candidates:
            a, b = find(i), find(j)
            if a != b and sources[a].isdisjoint(sources[b]):
                parent[b] = a
                sources[a].update(sources[b])
                accepted += 1
    buckets = {}
    for i, p in enumerate(props):
        buckets.setdefault(find(i), []).append(p)
    groups = sorted(buckets.values(), key=lambda g: -max(x.confidence for x in g))
    image = np.zeros((h, w), "int32")
    ranks = [0.0]
    changed = 0
    for group in groups:
        confidence = max(q.confidence for q in group)
        if len(group) == 1 or method != "vote":
            px = (
                np.unique(np.concatenate([p.pixels for p in group]))
                if len(group) > 1
                else group[0].pixels
            )
        else:
            # Compare repeated masks only where the member windows actually observe the object support.
            px, inv = np.unique(
                np.concatenate([p.pixels for p in group]), return_inverse=True
            )
            yy, xx = np.divmod(px, w)
            num = np.zeros(len(px), "float32")
            den = np.zeros(len(px), "float32")
            start = 0
            for p in group:
                y, x, ph, pw = p.tile
                loc = (yy >= y) & (yy < y + ph) & (xx >= x) & (xx < x + pw)
                boundary = np.minimum.reduce(
                    (yy - y, y + ph - 1 - yy, xx - x, x + pw - 1 - xx)
                )
                taper = (0.18 + 0.82 * np.clip(boundary / 48.0, 0, 1)) * max(
                    0.15, p.confidence
                )
                den[loc] += taper[loc]
                ix = inv[start : start + len(p.pixels)]
                num[ix] += taper[ix]
                start += len(p.pixels)
            px = px[num >= 0.5 * den]
        old = image.ravel()[px]
        safe = (old == 0) & valid.ravel()[px]
        changed += int((old != 0).sum())
        image.ravel()[px[safe]] = len(ranks)
        ranks.append(confidence)
    return (
        image,
        np.asarray(ranks, "float32"),
        dict(
            proposals=len(props),
            groups=len(groups),
            links=accepted,
            conflict_pixels=changed,
        ),
    )


def project(label, valid5, meter):
    h, w = label.shape
    m = round(5 / meter)
    yh, xw = valid5.shape
    p = np.flatnonzero(label)
    y, x = np.divmod(p, w)
    keep = (y // m < yh) & (x // m < xw)
    y, x, p = y[keep], x[keep], p[keep]
    c = (y // m) * xw + x // m
    k = 1 + int(label.max())
    ans = np.zeros(valid5.shape, "int32")
    if len(p):
        v, n = np.unique(c.astype("int64") * k + label.ravel()[p], return_counts=True)
        g, i = np.divmod(v, k)
        order = np.lexsort((i, -n, g))
        first = order[np.r_[True, np.diff(g[order]) != 0]]
        area = np.bincount(c, minlength=ans.size)
        good = first[2 * area[g[first]] >= m * m]
        ans.ravel()[g[good]] = i[good]
    return np.where(valid5, ans, 0)
