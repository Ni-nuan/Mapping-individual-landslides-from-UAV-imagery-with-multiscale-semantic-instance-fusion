"""Multiscale separation, object screening, contour refinement and recovery."""

from pathlib import Path
from partition import partition_scene, refine_native
import numpy as np
from scipy import ndimage as ndi, sparse
from skimage.measure import label
from skimage.segmentation import watershed


def restore(f, z):
    # Reassign pixels of weak children within a surviving parent, leave unsupported islands out.

    restored = z.copy()
    for i, sl in enumerate(ndi.find_objects(f.z), 1):
        region = f.z[sl] == i
        lost = region & (z[sl] == 0)
        if not lost.any():
            continue
        seeds = region & (z[sl] > 0)
        if not seeds.any():
            continue
        idx = ndi.distance_transform_edt(
            ~seeds, return_distances=False, return_indices=True
        )
        restored[sl][lost] = z[sl][tuple(idx[:, lost])]
    return restored


def reindex(z):
    _, idx = np.unique(z, return_inverse=True)
    return idx.reshape(z.shape).astype("i")


class Evidence:
    def __init__(self, folder, z, p, v):
        self.z, self.p, self.v = z, p, v
        fields = []
        proposals = []
        meta = []
        for i, k in enumerate((5, 8, 10, 16)):
            with np.load(folder / f"view_{k}.npz") as a:
                fields.append(a["sem"])
                info = a["info"]
                info[:, 2] += 4 * i
                meta.append(info)
                proposals.append(
                    sparse.csr_matrix(
                        (
                            a["frac"],
                            a["ids"],
                            np.r_[0, np.cumsum(info[:, 0].astype(int))],
                        ),
                        shape=(len(info), p.size),
                    )
                )
        self.mid = np.mean(fields[1:3], axis=0)
        self.unanimous = np.all(np.stack(fields) >= 0.45, axis=0)
        info = np.vstack(meta)
        self.mask = sparse.vstack(proposals, format="csr")
        self.conf = info[:, 1] * np.where(info[:, 3] > 0, 1, 0.6)
        self.view = info[:, 2].astype(int)
        self.area = self.mask.sum(1).A1
        self.order = np.argsort(-self.conf)
        self.start = self.separate()
        self.count = np.bincount(self.start.ravel())
        self.vote, self.peak, _ = self.evidence(self.start)
        # A disconnected reference-free test: a child must span a whole foreground component.
        cc = label(self.start > 0, connectivity=2)
        ids = np.zeros(len(self.count), "i")
        ids[self.start] = cc
        self.alone = self.count == np.bincount(cc.ravel())[ids]

    def markers(self, cut, free):
        m = self.mask
        native = np.zeros(self.z.size, "i")
        for i in self.order:
            if self.conf[i] < cut:
                break
            sl = slice(*m.indptr[i : i + 2])
            ids = m.indices[sl][m.data[sl] >= 0.5]
            if len(ids) < 2:
                continue
            available = ids[native[ids] == 0]
            if len(available) >= max(2, free * len(ids)):
                native[available] = i + 1
        return native.reshape(self.p.shape)

    def separate(self):
        p = self.p
        z = self.z.copy()
        native = self.markers(0.35, 0.65)
        size = np.bincount(native.ravel())
        offset = z.max()
        for i, sl in enumerate(ndi.find_objects(z), 1):
            if sl is None:
                continue
            region = z[sl] == i
            seeds = native[sl] * region
            ids, n = np.unique(seeds[region], return_counts=True)
            keep = ids[(ids > 0) & (n >= 2) & (n >= size[ids] * 0.2)]
            if len(keep) < 2:
                continue
            seeds[~np.isin(seeds, keep)] = 0
            parts = watershed(-p[sl], seeds, mask=region, connectivity=2)
            if (parts[region] == 0).any():
                continue
            _, code = np.unique(parts[region], return_inverse=True)
            z[sl][region] = code + offset + 1
            offset += len(keep)
        return reindex(z)

    def evidence(self, z, paint=False):
        count = np.bincount(z.ravel())
        idx = np.flatnonzero(z)
        obj = sparse.csr_matrix(
            (np.ones(len(idx), "f"), (idx, z.ravel()[idx])), shape=(z.size, len(count))
        )
        overlap = (self.mask @ obj).tocoo()
        i, j, a = overlap.row, overlap.col, overlap.data
        iou = a / (self.area[i] + count[j] - a)
        strength = iou * np.sqrt(self.conf[i])
        match = np.zeros((len(count), 16))
        np.maximum.at(match, (j, self.view[i]), strength)
        vote = 0.5 * (match.mean(1) + match.max(1))
        peak = match.reshape(len(count), -1, 4).mean(2).max(1)
        if not paint:
            return vote, peak, None
        # One proposal per object and view. Attenuate weak and truncated masks.
        ok = (iou >= 0.25) & (strength == match[j, self.view[i]])
        weights = sparse.csr_matrix(
            (strength[ok] ** 2, (j[ok], i[ok])), shape=(len(count), len(self.conf))
        )
        weights = sparse.diags(1 / np.maximum(1e-8, weights.sum(1).A1)) @ weights
        paint = (weights.astype("f") @ self.mask).tocoo()
        return vote, peak, paint

    def protect(self, floor=0.20):
        # Preserve isolated detections supported at one scale even when other scales cannot resolve them.
        support = self.vote
        keep = (self.count >= 3) & (
            (self.count >= 20) | (self.vote >= 0.24) | (self.alone & (support >= floor))
        )
        keep[0] = False
        return reindex(restore(self, np.where(keep[self.start], self.start, 0)))

    def consensus(self, z):
        vote, peak, occ = self.evidence(z, True)
        # Weighted mask occupancy for the current object, not the closest competing proposal.
        near = ndi.distance_transform_edt(
            z == 0, return_distances=False, return_indices=True
        )
        owner = z[tuple(near)]
        ok = owner.ravel()[occ.col] == occ.row
        shape = np.zeros_like(self.p)
        shape.ravel()[occ.col[ok]] = occ.data[ok]
        count = np.bincount(z.ravel())
        return z, vote, peak, owner, shape, count

    def update(self, state, mix=0.5, beta=0.15, thr=0.475, adaptive=0.10, extend=0.24):
        z, vote, peak, owner, shape, count = state
        small = np.clip((50 - count[owner]) / 30, 0, 1)
        sem = self.p + mix * (self.mid - self.p)
        weight = beta * np.clip((vote[owner] - 0.12) / 0.25, 0, 1)
        soft = sem + weight * (shape - sem)
        # Relax edges of spatially small objects if most local probabilities are weak.
        peak_sem = ndi.maximum(sem, z, np.arange(len(count)))
        target = thr - adaptive * small * np.clip((0.95 - peak_sem[owner]) / 0.35, 0, 1)
        rim = ndi.maximum_filter(z > 0, 3) & self.v
        out = np.where((soft >= target) & rim, owner, 0)
        out[(z > 0) & (sem > 0.49) & (count[z] <= 20)] = z[
            (z > 0) & (sem > 0.49) & (count[z] <= 20)
        ]
        # Retain one connected component per identity.
        before = out > 0
        parts = label(out, connectivity=2)
        sizes = np.bincount(parts.ravel())
        keys = np.zeros(len(sizes), "i")
        keys[parts] = out
        winners = np.zeros(len(count), "i")
        order = np.argsort(sizes, kind="stable")
        winners[keys[order]] = order
        out[parts != winners[out]] = 0
        core = out > 0
        if extend:
            weak = label((sem >= 0.30) & self.v, connectivity=2)
            candidate = (np.bincount(weak.ravel()) >= 3) & (
                np.bincount(weak.ravel()) <= 35
            )
            candidate[np.unique(weak[ndi.maximum_filter(out > 0, 3)])] = False
            candidate[0] = False
            islands = reindex(np.where(candidate[weak], weak, 0))
            if islands.any():
                votes, top, _ = self.evidence(islands)
                mask = (0.5 * (votes + top))[islands] >= extend
                out[mask] = islands[mask] + out.max()
        return reindex(out), core, before, sem, rim, owner

    def recover(self, pre, z, core, before, sem, rim, owner):
        mapping = np.zeros(int(pre.max()) + 1, "i")
        mapping[owner[core]] = z[core]
        link = mapping[owner]
        dist = ndi.distance_transform_edt(z == 0)
        pieces = before & (z == 0)
        edge = (pre > 0) & ~before & (z == 0)
        outside = (self.z == 0) & rim & (z == 0) & ~before
        bridge = ndi.maximum_filter(pieces, 3) & (dist < 1.5) & edge & (sem >= 0.4)
        score, _, paint = self.evidence(z, True)
        band = (
            (self.mid >= 0.5)
            & (edge | outside)
            & ((score[link] < 0.75) | self.unanimous)
        )
        domain = (z > 0) | pieces | band | bridge
        z = z.copy()
        # Grow each historical ID only through cells owned by that same ID.
        initial = np.where(z > 0, z, np.where(domain, link, 0))
        part = label(initial, connectivity=2)
        accepted = np.zeros(part.max() + 1, bool)
        accepted[part[z > 0]] = True
        z[accepted[part]] = initial[accepted[part]]
        # Residual cells compete by object-specific occupancy from proposals associated with surviving IDs.
        fringe = domain & (z == 0)
        scores = paint.tocsr()
        while fringe.any():
            y, x = np.nonzero(fringe)
            pad = np.pad(z, 1)
            adj = np.stack(
                [
                    pad[y + i, x + j]
                    for i in range(3)
                    for j in range(3)
                    if (i, j) != (1, 1)
                ]
            )
            ready = adj.max(0) > 0
            if not ready.any():
                break
            y, x, adj = y[ready], x[ready], adj[:, ready]
            cells = y * z.shape[1] + x
            votes = np.asarray(scores[adj.ravel(), np.tile(cells, 8)]).reshape(
                adj.shape
            )
            # Add a small preference for more adjacent cells of the same identity.
            same = (adj[:, None] == adj[None, :]).sum(1)
            merit = np.where(adj > 0, votes + same / 100, -1)
            z[y, x] = adj[merit.argmax(0), np.arange(len(y))]
            fringe[y, x] = False

        return z


def inventory(folder, parent, probability, valid):
    """Return final labels and support indexed by ID, with background at zero."""
    e = Evidence(folder, parent, probability, valid)
    pre = e.protect()
    base, *context = e.update(e.consensus(pre))
    final = e.recover(pre, base, *context)
    assert np.array_equal(final[base > 0], base[base > 0])
    assert not (final[~valid] > 0).any()
    return final, e.evidence(final)[0]


def reconstruct(folder):
    with np.load(folder / "base.npz") as a:
        p, v, native = a["probability"], a["valid"], a["native"]
    z = partition_scene((p >= 0.45) & v)
    parent = refine_native(z, native, p)
    return inventory(folder, parent, p, v)


if __name__ == "__main__":
    data = Path(__file__).parent / "data"
    labels, support = reconstruct(data / "evidence")
    with np.load(data / "UAV3.npz") as target:
        np.testing.assert_array_equal(labels, target["SlideSIF"])
        np.testing.assert_allclose(support, target["support"], rtol=1e-6, atol=1e-8)
    print(f"Verified {len(support) - 1} objects and {np.count_nonzero(labels)} cells")
