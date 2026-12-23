"""Geometric partition and native marker refinement on the 5 m foreground."""

from pathlib import Path
import json
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

CONNECTIVITY = np.ones((3, 3), bool)
gate = json.loads((Path(__file__).parent / "weights" / "partition.json").read_text())


def partition(mask, surface, spacing, min_area):
    if mask.sum() < 2 * min_area:
        return mask.astype(np.int32)
    peaks = peak_local_max(
        surface,
        min_distance=spacing,
        exclude_border=False,
        labels=mask.astype(np.uint8),
    )
    if len(peaks) < 2:
        return mask.astype(np.int32)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, 1 + len(peaks))
    result = watershed(-surface, markers, mask=mask, connectivity=CONNECTIVITY)
    if min_area > 1:
        sizes = np.bincount(result.ravel(), minlength=len(peaks) + 1)[1:]
        keep = np.flatnonzero(sizes >= min_area) + 1
        if len(keep) < 2:
            return mask.astype(np.int32)
        if len(keep) < len(peaks):
            chosen = peaks[keep - 1]
            markers.fill(0)
            markers[tuple(chosen.T)] = np.arange(1, 1 + len(chosen))
            result = watershed(-surface, markers, mask=mask, connectivity=CONNECTIVITY)
    return result


def edges(labels, distance):
    count = int(labels.max())
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    peaks = np.zeros(count + 1, dtype=float)
    np.maximum.at(peaks, labels.ravel(), distance.ravel())
    if count < 2:
        return sizes, np.empty((0, 2), dtype=int), np.empty(0)
    pair_saddles = {}
    for a, b, da, db in [
        (labels[:, :-1], labels[:, 1:], distance[:, :-1], distance[:, 1:]),
        (labels[:-1, :], labels[1:, :], distance[:-1, :], distance[1:, :]),
        (labels[:-1, :-1], labels[1:, 1:], distance[:-1, :-1], distance[1:, 1:]),
        (labels[1:, :-1], labels[:-1, 1:], distance[1:, :-1], distance[:-1, 1:]),
    ]:
        active = (a != b) & (a > 0) & (b > 0)
        xy = np.sort(np.column_stack((a[active], b[active])), axis=1)
        for (left, right), saddle in zip(xy, np.minimum(da[active], db[active])):
            key = (left, right)
            pair_saddles[key] = max(saddle, pair_saddles.get(key, 0))
    pairs = np.array(list(pair_saddles), dtype=int).reshape(-1, 2)
    depths = 1 - np.array(list(pair_saddles.values())) / peaks[pairs].min(axis=1)
    return sizes, pairs, depths


def agreement(left, right):
    """Symmetric mean best IoU between region pairs; background is excluded."""
    a, b = int(left.max()), int(right.max())
    if min(a, b) < 2:
        return 0.0
    fg = left > 0
    key = (left[fg] - 1) * b + (right[fg] - 1)
    inter = np.bincount(key, minlength=a * b).reshape(a, b)
    iou = inter / (inter.sum(1)[:, None] + inter.sum(0) - inter)
    return float(0.5 * (iou.max(0).mean() + iou.max(1).mean()))


def object_features(mask, coords, distance, meter, scales):
    foreground = distance[coords]
    size = len(foreground)
    area = size * meter**2
    perimeter = np.count_nonzero(np.diff(mask, axis=0)) + np.count_nonzero(
        np.diff(mask, axis=1)
    )
    moments = np.cov(np.array(coords), bias=True) if size > 1 else np.zeros((2, 2))
    low, high = np.linalg.eigvalsh(moments + np.eye(2) / 12)
    skel = skeletonize(mask)
    neighbors = (
        ndi.convolve(
            skel.astype("int8"), np.ones((3, 3), dtype="int8"), mode="constant"
        )
        - skel
    )
    junction = skel & (neighbors >= 3)
    # Count clusters and ignore isolated one-cell tips next to a junction.
    endpoints = (
        skel
        & (neighbors == 1)
        & ~ndi.binary_dilation(junction, structure=np.ones((3, 3)))
    )
    return dict(
        log_cells=np.log1p(size),
        log_area_m2=np.log1p(area),
        compactness=4 * np.pi * size / perimeter**2,
        elongation=np.log(high / low) / 2,
        edt_peak=foreground.max(),
        edt_median=np.median(foreground),
        edt_cv=foreground.std() / foreground.mean(),
        width_ratio=foreground.max() / np.sqrt(size),
        scale_count_range=np.ptp([labels.max() for labels in scales]),
        skeleton_length_ratio=skel.sum() / np.sqrt(size),
        endpoints=int(endpoints.sum()),
        branch_clusters=ndi.label(junction, structure=np.ones((3, 3)))[1],
        branch_width=distance[junction].mean() / foreground.max()
        if junction.any()
        else 0.0,
    )


def partition_features(labels, distance, scales):
    sizes, _, neck = edges(labels, distance)
    count = len(sizes) - 1
    portions = sizes[1:] / sizes[1:].sum()
    stats = [agreement(labels, other) for other in scales]

    def cuts(a, b):
        return np.count_nonzero((a != b) & (a > 0) & (b > 0))

    boundary = cuts(labels[:, 1:], labels[:, :-1]) + cuts(labels[1:, :], labels[:-1, :])
    peaks = np.zeros(count + 1)
    np.maximum.at(peaks, labels.ravel(), distance.ravel())
    mean_depth, weak_depth, max_depth = (
        (neck.mean(), neck.min(), neck.max()) if len(neck) else (0.0, 0.0, 0.0)
    )
    score = (
        (mean_depth + weak_depth) / 2
        - 0.10
        - 0.18 * np.log2(count)
        - max(0, 0.08 - portions.min())
        if count > 1
        else 0.0
    )
    return dict(
        count=count,
        min_fraction=portions.min(),
        area_cv=portions.std() / portions.mean(),
        small_fraction=portions[portions < 0.08].sum(),
        mean_depth=mean_depth,
        weak_depth=weak_depth,
        max_depth=max_depth,
        boundary_per_width=boundary / max(1.0, distance.max()),
        peak_balance=peaks[1:].min() / peaks[1:].max(),
        scale_agreement=np.mean(stats),
        scale_support=np.mean(np.asarray(stats) >= 0.8),
        legacy_score=score,
    )


def edges_vectorized(labels, distance):
    """Maximize saddles per pair while preserving legacy first-edge ordering."""
    k = int(labels.max()) + 1
    if k < 3 or labels.size < 4096:
        return edges(labels, distance)
    sizes = np.bincount(labels.ravel(), minlength=k)
    peaks = np.zeros(k)
    np.maximum.at(peaks, labels.ravel(), distance.ravel())
    keys = []
    heights = []
    for a, b, da, db in [
        (labels[:, :-1], labels[:, 1:], distance[:, :-1], distance[:, 1:]),
        (labels[:-1, :], labels[1:, :], distance[:-1, :], distance[1:, :]),
        (labels[:-1, :-1], labels[1:, 1:], distance[:-1, :-1], distance[1:, 1:]),
        (labels[1:, :-1], labels[:-1, 1:], distance[1:, :-1], distance[:-1, 1:]),
    ]:
        active = (a != b) & (a > 0) & (b > 0)
        x, y = a[active], b[active]
        keys.append(np.minimum(x, y).astype("int64") * k + np.maximum(x, y))
        heights.append(np.minimum(da[active], db[active]))
    pairs, first, reverse = np.unique(
        np.concatenate(keys), return_index=True, return_inverse=True
    )
    maxima = np.zeros(len(pairs))
    np.maximum.at(maxima, reverse, np.concatenate(heights))
    first = first.argsort()
    xy = np.stack(divmod(pairs[first], k), axis=1)
    return sizes, xy, 1 - maxima[first] / peaks[xy].min(axis=1)


class Partitions:
    def __init__(self, mask):
        self.mask = mask
        self.distance = ndi.distance_transform_edt(mask)
        self.surfaces = {0.0: self.distance}
        self.baselines = {}
        self.geometry = None
        self.merge_geometry = {}

    def ws(self, spacing, sigma, area):
        key = (spacing, sigma, area)
        if key not in self.baselines:
            if sigma not in self.surfaces:
                self.surfaces[sigma] = ndi.gaussian_filter(self.distance, sigma)
            self.baselines[key] = partition(
                self.mask, self.surfaces[sigma], spacing, area
            )
        return self.baselines[key]


class ExactPartitions(Partitions):
    """Score splits and basin merges with deterministic tie order."""

    def __init__(self, mask):
        super().__init__(mask)
        self.graph_cache = {}

    def graph(self, p):
        key = p.tobytes()
        if key not in self.graph_cache:
            self.graph_cache[key] = edges_vectorized(p, self.distance)
        return self.graph_cache[key]

    def scoring(self, p):
        sizes, _, depth = self.graph(p)
        if len(sizes) < 3 or len(depth) == 0:
            return 0.0, 0.0
        return float(0.5 * depth.mean() + 0.5 * depth.min()), float(
            sizes[1:].min() / sizes[1:].sum()
        )

    def candidates(self, single_scale=False):
        if self.geometry is None:
            width = np.quantile(self.distance[self.mask], 0.9)
            spacing = max(1, int(round(0.75 * width)))
            sigmas = np.clip(np.array([0.0, 0.30, 0.65]) * width, 0, 3)
            parts = [self.ws(spacing, float(sigma), 3) for sigma in sigmas]
            geom = [self.scoring(p) for p in parts]
            self.geometry = [
                (p, e, b, 0.0, f"scale_{i}")
                for i, (p, (e, b)) in enumerate(zip(parts, geom))
            ]
        return self.geometry[1:2] if single_scale else self.geometry

    def choose(
        self,
        evidence_floor,
        complexity,
        stability_weight=0,
        single_scale=False,
        force_split=False,
        merge=False,
    ):
        candidates = self.candidates(single_scale)
        if merge:
            if single_scale not in self.merge_geometry:
                expanded = list(candidates)
                fine = candidates[0][0]
                if fine.max() > 1:
                    sizes, pairs, depth = self.graph(fine)
                    edges_sorted = sorted(zip(pairs, depth), key=lambda edge: edge[1])
                    for threshold in (0.12, 0.26, 0.40):
                        counts = sizes.copy()
                        parent = np.arange(len(counts))

                        def root(i):
                            while parent[i] != i:
                                i = parent[i]
                            return i

                        for (a, b), neck in edges_sorted:
                            a, b = root(a), root(b)
                            if a != b and (
                                neck < threshold or min(counts[a], counts[b]) < 3
                            ):
                                parent[b] = a
                                counts[a] += counts[b]
                        _, lut = np.unique(
                            [root(i) for i in range(len(counts))], return_inverse=True
                        )
                        out = lut[fine].astype("int32")
                        evidence, balance = self.scoring(out)
                        expanded.append(
                            (out, evidence, balance, 0, f"merge_{threshold}")
                        )
                self.merge_geometry[single_scale] = expanded
            candidates = self.merge_geometry[single_scale]
        best = self.mask.astype("int32")
        best_score = -np.inf if force_split else 0.0
        for p, e, b, _, source in candidates:
            count = int(p.max())
            if count < 2:
                continue
            score = e - evidence_floor - complexity * np.log2(count) - max(0, 0.08 - b)
            if stability_weight:
                stable = 0.0
                if source.startswith("scale_"):
                    stable = (
                        sum(
                            agreement(p, other)
                            for other, _, _, _, key in self.geometry
                            if key != source
                        )
                        / 2
                    )
                score -= stability_weight * (1 - stable)
            if score > best_score:
                best, best_score = p, score
        return best


def split(mask):
    whole = mask.astype("int32")
    if mask.sum() < 6:
        return whole
    geom = ExactPartitions(mask)
    best = geom.choose(evidence_floor=0.1, complexity=0.18, merge=True)
    if best.max() < 2:
        return whole
    scales = [v[0] for v in geom.candidates()]
    features = object_features(mask, np.nonzero(mask), geom.distance, 5, scales)
    features.update(partition_features(best, geom.distance, scales))
    x = np.array([features[k] for k in gate["features"]])
    margin = ((x - gate["mean"]) / gate["scale"]) @ gate["coefficients"] + gate[
        "intercept"
    ]
    return best if margin >= 0 else whole


def partition_scene(mask):
    components, _ = ndi.label(mask, structure=CONNECTIVITY)
    result = np.zeros(mask.shape, np.int32)
    offset = 0
    for i, region in enumerate(ndi.find_objects(components), 1):
        domain = components[region] == i
        # Preserve the local row order used to break watershed ties.
        chosen = split(np.pad(domain[::-1], 1))[1:-1, 1:-1][::-1]
        result[region][domain] = chosen[domain] + offset
        offset += int(chosen.max())
    return result


def refine_native(native, objects, probability):
    area = np.bincount(objects.ravel())
    result = np.zeros(native.shape, dtype="int32")
    offset = 0
    for index, region in enumerate(ndi.find_objects(native), start=1):
        if region is None:
            continue
        mask = native[region] == index
        obj = objects[region]
        ids, count = np.unique(obj[mask & (obj > 0)], return_counts=True)
        keep = ids[(count >= 2) & (count >= 0.2 * area[ids])]
        if len(keep) < 2:
            offset += 1
            result[region][mask] = offset
            continue
        marker = np.zeros(obj.shape, dtype="int32")
        for seed, ident in enumerate(keep, start=1):
            marker[mask & (obj == ident)] = seed
        pieces = watershed(-probability[region], marker, mask=mask, connectivity=2)
        for seed, ident in enumerate(keep, start=1):
            selected = pieces == seed
            result[region][selected] = offset + seed
        offset += len(keep)
        remainder = mask & (pieces == 0)
        if remainder.any():
            residual, count = ndi.label(remainder, structure=np.ones((3, 3), bool))
            result[region][remainder] = offset + residual[remainder]
            offset += count
    np.testing.assert_array_equal(native > 0, result > 0)
    return result
