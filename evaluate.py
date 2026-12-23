"""Evaluate the UAV3 inventory using fractional reference intersections."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

data = Path(__file__).parent / "data"
FIELDS = [
    "iou_sum",
    "tp",
    "fp",
    "fn",
    "small_tp",
    "small_ref",
    "PixelTP",
    "PixelFP",
    "PixelFN",
    "PixelTN",
]


def scores(a):
    i, tp, fp, fn, s, sn, t, p, n, b = np.asarray(a, dtype=float).T

    def frac(x, y):
        return np.divide(x, y, out=np.zeros_like(y, dtype=float), where=y != 0)

    fg = frac(t, t + p + n)
    bg = frac(b, b + p + n)
    return dict(
        PQ=frac(2 * i, 2 * tp + fp + fn),
        RQ=frac(2 * tp, 2 * tp + fp + fn),
        SQ=frac(i, tp),
        mIoU=(fg + bg) / 2,
        FGIoU=fg,
        BGIoU=bg,
        PixelF1=frac(2 * t, 2 * t + p + n),
        PixelRecall=frac(t, t + n),
        PixelPrecision=frac(t, t + p),
        InstancePrecision=frac(tp, tp + fp),
        InstanceRecall=frac(tp, tp + fn),
        small_recall=frac(s, sn),
        tp=tp,
        fp=fp,
        iou_sum=i,
        PixelTP=t,
        PixelFP=p,
    )


def ap(edges, ranking, nref):
    by = {
        k: list(zip(g.ref_id, g.iou))
        for k, g in edges.sort_values(
            ["pred_id", "iou", "ref_id"], ascending=[True, False, True]
        ).groupby("pred_id")
    }
    out = []
    for cutoff in np.arange(0.5, 1, 0.05):
        seen = set()
        hit = []
        for i in ranking:
            match = None
            for ref, overlap in by.get(i, ()):
                if overlap < cutoff - 1e-12:
                    break
                if ref not in seen:
                    match = ref
                    break
            if match is not None:
                seen.add(match)
            hit.append(match is not None)
        t = np.cumsum(hit)
        r = t / nref
        p = t / np.arange(1, len(t) + 1)
        out.append(
            np.r_[np.maximum.accumulate(p[::-1])[::-1], 0][
                np.searchsorted(r, np.linspace(0, 1, 101))
            ].mean()
        )
    return np.asarray(out)


def measures(z, reference, valid, e, ra, small, union):
    assert not (z[~valid] > 0).any()
    count = np.bincount(z.ravel())
    c = np.bincount(2 * (z[valid] > 0) + reference[valid], minlength=4)[[3, 2, 1, 0]]
    a = e.assign(pred_id=z[e.row, e.col])
    a = a[a.pred_id > 0].groupby(["ref_id", "pred_id"]).fraction.sum().reset_index()
    a["iou"] = a.fraction / (a.ref_id.map(ra) + count[a.pred_id] - a.fraction)
    h = a[a.iou > 0.5]
    if len(h) == h.ref_id.nunique() == h.pred_id.nunique():
        g = h
    else:
        ru, ix = np.unique(h.ref_id, return_inverse=True)
        pu, jx = np.unique(h.pred_id, return_inverse=True)
        mat = np.zeros((len(ru), len(pu)))
        mat[ix, jx] = len(h) + h.iou
        i, j = linear_sum_assignment(mat, maximize=True)
        m = mat[i, j] > 0
        g = pd.DataFrame(
            dict(ref_id=ru[i[m]], pred_id=pu[j[m]], iou=mat[i[m], j[m]] - len(h))
        )
    num = np.count_nonzero(count[1:])
    stats = np.r_[
        g.iou.sum(),
        len(g),
        num - len(g),
        len(ra) - len(g),
        g.ref_id.isin(small).sum(),
        len(small),
        c,
    ]
    fmap = 25 * np.count_nonzero(z)
    cover = union[z > 0].sum() * 25
    area = union.sum() * 25
    extra = dict(
        wrong_area_m2=fmap - cover,
        missed_area_m2=area - cover,
        total_area_relative_bias=(fmap - area) / area,
        count_relative_bias=(num - len(ra)) / len(ra),
        N_reference=len(ra),
        N_prediction=num,
    )
    return dict(zip(FIELDS, stats)) | scores(stats) | extra, a, g.ref_id


def evaluate(z, support):
    with np.load(data / "reference.npz") as ref:
        e = pd.DataFrame(dict(ref))
    with np.load(data / "UAV3.npz") as scene:
        u, v = scene["reference_fraction"], scene["valid"]
    area = e.groupby("ref_id").fraction.sum()
    small = set(area[area * 25 <= 500.000001].index)
    binary = u >= 0.5 - 1e-12
    ref = np.zeros(z.shape, np.int32)
    ref[e.row, e.col] = e.winner
    ref[~binary] = 0
    touching = set()
    for a, b in [(ref[1:], ref[:-1]), (ref[:, 1:], ref[:, :-1])]:
        m = (a != b) & (a > 0) & (b > 0)
        touching.update(np.unique(np.r_[a[m], b[m]]))
    s, edges, hits = measures(z, binary, v, e, area, small, u)
    ids = np.flatnonzero(np.bincount(z.ravel()))[1:]
    ranking = ids[np.argsort(-support[ids], kind="stable")]
    precision = ap(edges, ranking, len(area))
    s.update(
        AP=precision.mean(),
        AP50=precision[0],
        AP75=precision[5],
        touch=len(touching & set(hits)) / len(touching),
    )
    return s


if __name__ == "__main__":
    with np.load(data / "UAV3.npz") as g:
        s = evaluate(g["SlideSIF"], g["support"])
        union = g["reference_fraction"]
        gain = (
            np.abs((g["prior"] > 0) - union) - np.abs((g["SlideSIF"] > 0) - union)
        ).sum() * 25
    columns = [
        (
            "Table2",
            [
                "PixelPrecision",
                "PixelRecall",
                "PixelF1",
                "FGIoU",
                "mIoU",
                "RQ",
                "PQ",
                "AP50",
                "AP",
            ],
        ),
        (
            "Table3",
            [
                "InstancePrecision",
                "InstanceRecall",
                "SQ",
                "AP75",
                "small_recall",
                "touch",
            ],
        ),
    ]
    for table, keys in columns:
        t = pd.read_csv(data / f"{table}.csv")
        expected = (
            t[(t.scene == "Zixing, UAV3") & (t.method == "SlideSIF")]
            .iloc[0, 2:]
            .to_numpy(float)
        )
        values = np.array([100 * s[k] for k in keys])
        np.testing.assert_allclose(values, expected, rtol=0, atol=0.00501)
        print(table, ", ".join(f"{k} {x:.2f}%" for k, x in zip(keys, values)))
    print(
        f"{s['N_prediction']} objects, {gain:,.0f} m² less spatial disagreement after recovery"
    )
