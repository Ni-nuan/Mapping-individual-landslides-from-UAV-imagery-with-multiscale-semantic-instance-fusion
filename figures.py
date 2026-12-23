"""Redraw the spatial recovery and inventory panels from the released 5 m grids."""

from pathlib import Path
import numpy as np
import pandas as pd
from rasterio.features import shapes
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.textpath import TextToPath
from matplotlib.font_manager import FontProperties

E = Path(__file__).parent / "data"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


models = ["LSDFormer", "Mask R-CNN", "LSY-LF", "SlideSIF"]
methods = ["Reference"] + models
method_colors = ["#333333", "#4E79A7", "#D49A4E", "#9278A8", "#21867A"]
ink = INK = gray = "#000000"
gridline = "#DFDFDF"
font = (
    "Times New Roman"
    if any(f.name == "Times New Roman" for f in mpl.font_manager.fontManager.ttflist)
    else "DejaVu Serif"
)
mpl.rcParams.update(
    {
        "font.family": font,
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "Paper04Results",
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": gray,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "axes.labelpad": 2,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "axes.unicode_minus": True,
        "image.composite_image": False,
        "path.simplify": False,
        "savefig.facecolor": "white",
    }
)


class Page:
    def __init__(self, n, h):
        self.n = n
        self.h = h
        self.fig = plt.figure(figsize=(174 / 25.4, h / 25.4), dpi=140)
        self.paper = self.axes(0, 0, 174, h, False)
        self.paper.set(xlim=(0, 174), ylim=(h, 0))
        self.paper.set_in_layout(False)

    def axes(self, x, y, w, h, chart=True):
        ax = self.fig.add_axes([x / 174, 1 - (y + h) / self.h, w / 174, h / self.h])
        if not chart:
            ax.set_axis_off()
        return ax

    def label(self, x, y, text, size=8.5, color=ink, bold=False, align="left", **kw):
        self.paper.text(
            x,
            y,
            text,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            **kw,
        )

    def title(self, x, y, text):
        self.label(x, y, text, 10.7, bold=True)

    def export(self):
        for ext in ("png", "pdf"):
            self.fig.savefig(f"Fig{self.n}.{ext}", dpi=480)
        plt.close(self.fig)


def path_from_rings(rings):
    return MPath.make_compound_path(*(MPath(np.asarray(r), closed=True) for r in rings))


def polygons(ax, labels, fill, edge="white", alpha=0.42, lw=0.43):
    for geom, i in shapes(labels.astype("int32"), mask=labels > 0):
        col = fill[int(i)] if isinstance(fill, dict) else fill
        ax.add_patch(
            PathPatch(
                path_from_rings(geom["coordinates"]),
                facecolor=to_rgba(col, alpha),
                edgecolor=edge,
                lw=lw,
                joinstyle="miter",
                clip_on=True,
            )
        )


def line(ax, x, y, col=gray, w=0.6, **kw):
    ax.plot(x, y, color=col, lw=w, solid_capstyle="butt", **kw)


def error_map(z, valid, u):
    background = np.array(to_rgb("#F5F6F2"))
    reference = np.array(to_rgb(method_colors[0]))
    overlap = np.array(to_rgb("#126D65"))
    missed = np.array(to_rgb("#E4AB38"))
    excess = np.array(to_rgb("#B84D37"))
    f = u[:, :, None]
    if z is None:
        out = f * reference + (1 - f) * background
    else:
        out = np.where(
            (z > 0)[:, :, None],
            f * overlap + (1 - f) * excess,
            f * missed + (1 - f) * background,
        )
    out[~valid] = to_rgb("#CFD7DB")
    return np.uint8(np.rint(out * 255))


def key(page, x, y, col, name):
    page.paper.add_patch(
        Rectangle(
            (x, y - 1.3),
            3.6,
            2.6,
            fc=col,
            ec="#BCBCBC" if col == "#F5F6F2" else "none",
            lw=0.4,
        )
    )
    page.label(x + 4.8, y, name, 8.2)


def render7(v, u, z):
    # Keep the map sampling phase identical at 480 dpi.
    p = Page(7, 147 - 56 * 25.4 / 480)
    p.title(2, 3.5, "(a)  Inventory agreement")
    for i, k in enumerate(["Reference"] + models):
        x = 2 + 34.25 * i
        p.label(x + 16.5, 8.7, methods[i], 8.7, ink, True, "center")
        ax = p.axes(x, 11.4, 33, 33 * v.shape[0] / v.shape[1], False)
        ax.imshow(error_map(z.get(k), v, u), interpolation="antialiased")
    for x, c, n in [
        (2, method_colors[0], "Reference"),
        (23, "#126D65", "Agreement"),
        (45, "#E4AB38", "Omission"),
        (65, "#B84D37", "Commission"),
        (90, "#F5F6F2", "Background"),
        (113, "#CFD7DB", "Invalid"),
    ]:
        key(p, x, 52, c, n)
    line(p.paper, [134, 134 + 33 * 200 / v.shape[1]], [52, 52], ink, 1.6)
    p.label(142, 52, "1 km", 8)
    p.label(170, 52, "North up", 8, align="right")
    p.title(2, 59, "(b)  Object counts")
    p.title(2, 94, "(c)  Area contribution")
    p.title(92, 59, "(d)  Matched areas")
    df = read(E / "Size_classes.csv")
    df = df[df.model.isin(["Reference"] + models)]
    assert len(df) == 25
    top = None
    for j, (keyname, yy, upper, label) in enumerate(
        [("n", 63.5, 660, "Objects"), ("share", 98.5, 65, "Area share (%)")]
    ):
        ax = p.axes(14, yy, 74, 25.5)
        if j:
            ax.sharex(top)
        else:
            top = ax
        for m, k in enumerate(["Reference"] + models):
            vals = df[df.model == k].sort_values("bin")[keyname].to_numpy()
            ax.bar(
                np.arange(5) + (m - 2) * 0.162,
                vals * (100 if j else 1),
                0.155,
                color=method_colors[m],
                zorder=3,
            )
        ax.set(xlim=(-0.5, 4.5), ylim=(0, upper), ylabel=label)
        ax.set_yticks([0, 20, 40, 60] if j else [0, 200, 400, 600])
        ax.grid(axis="y", color=gridline, lw=0.48)
        if not j:
            ax.tick_params(axis="x", length=0, labelbottom=False)
    ax.set_xticks(range(5), ["≤200", "200–500", "500–2k", "2k–10k", ">10k"])
    ax.set_xlabel("Object area (m²)")
    # Centre the shared legend using the actual TNR text widths.
    prop = mpl.font_manager.FontProperties(size=8.2)
    lengths = [
        4.8 + TextToPath().get_text_width_height_descent(s, prop, False)[0] * 25.4 / 72
        for s in methods
    ]
    for group, y in [(range(3), 135.5), (range(3, 5), 140.5)]:
        gap = 5
        width = sum(lengths[i] for i in group) + gap * (len(group) - 1)
        gap = min(gap, (74 - sum(lengths[i] for i in group)) / (len(group) - 1))
        width = sum(lengths[i] for i in group) + gap * (len(group) - 1)
        x = 14 + (74 - width) / 2
        for i in group:
            key(p, x, y, method_colors[i], methods[i])
            x += lengths[i] + gap
    data = read(E / "Common_matches.csv")
    assert len(data) == 371 and data.ref_id.is_unique
    ax = p.axes(105.5, 65.5, 66.5, 66.5)
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(38, 36000),
        ylim=(38, 36000),
        xlabel="Reference area (m²)",
        ylabel="Predicted area (m²)",
    )
    ax.set_aspect("equal")
    ax.text(0.96, 0.06, f"n = {len(data)}", ha="right", transform=ax.transAxes)
    for k, c, marker in [
        ("LSDFormer", "#336393", "o"),
        ("SlideSIF", method_colors[4], "^"),
    ]:
        ax.scatter(
            data.ref_m2,
            data["pred_m2_" + k],
            s=13 if k == "LSDFormer" else 17,
            facecolor="none" if k == "LSDFormer" else c,
            edgecolor=c if k == "LSDFormer" else "none",
            marker=marker,
            linewidth=0.59,
            alpha=0.79 if k == "LSDFormer" else 0.86,
            zorder=4 if k == "LSDFormer" else 3,
            label=k,
        )
    ax.plot(
        [38, 36000],
        [38, 36000],
        color="#596164",
        lw=0.82,
        zorder=2,
        ls="--",
        label="1:1",
    )
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_ticks([100, 1000, 10000], ["100", "1,000", "10,000"])
        axis.set_minor_locator(mpl.ticker.NullLocator())
    ax.legend(
        loc="upper left",
        markerscale=1.25,
        labelspacing=0.2,
        handletextpad=0.4,
        handlelength=1.45,
        borderaxespad=0.2,
    )
    p.export()


def legends(p, mid, y):
    def width(name, size):
        return (
            TextToPath().get_text_width_height_descent(
                name, FontProperties(family=font, size=size), False
            )[0]
            * 25.4
            / 72
        )

    entries = [
        ("#315f82", "Prior cells"),
        ("#cdd7d8", "Other IDs"),
        ("#1c9582", "Added cells"),
        ("#70294b", "Prior reference (d)"),
        (INK, "Detail extent"),
    ]
    sizes = [5.5 + width(name, 8.3) for col, name in entries]
    gap = 6.5
    x = mid - (sum(sizes) + gap * 4) / 2
    for j, ((col, name), size) in enumerate(zip(entries, sizes)):
        if j == 3:
            line(p.paper, [x, x + 4], [y, y], col, 1.1)
        elif j == 4:
            p.paper.add_patch(
                Rectangle((x, y - 1.3), 4, 2.6, fc="none", ec=INK, ls="--", lw=0.75)
            )
        else:
            p.paper.add_patch(Rectangle((x, y - 1.3), 4, 2.6, fc=col, lw=0))
        p.label(x + 5.5, y, name, 8.3)
        x += size + gap
    # Centre the second key by its full extent including both endpoints and title.
    y += 7.2
    title = "Reference cover"
    length = 55
    x = (
        mid
        - (width(title, 8.5) + 4 + width("0%", 8.2) + 4 + length + width("100%", 8.2))
        / 2
    )
    p.label(x, y, title, 8.5)
    left = x + width(title, 8.5) + 4 + width("0%", 8.2) + 2
    p.label(left - 2, y, "0%", 8.2, align="right")
    p.label(left + length + 2, y, "100%", 8.2)
    for i in range(101):
        t = i / 100
        color = t * np.array(to_rgb("#077569")) + (1 - t) * np.array(to_rgb("#db743b"))
        p.paper.add_patch(
            Rectangle(
                (left + i * length / 101, y - 1.45),
                length / 101 + (0.38 if i < 100 else 0),
                2.9,
                antialiased=False,
                fc=color,
                lw=0,
            )
        )


def recovery(g):
    sel = [64, 885, 732, 1015]
    pair = g["reference_415"]
    old, new = g["prior"], g["SlideSIF"]
    x0, w, gap = 24, 47, 3
    height = w * 9 / 11
    bottom = 8 + 4 * height + 3 * 2.2
    p = Page(6, bottom + 17.5)
    for j, txt in enumerate(["Prior extent", "Added cells · detail", "Final extent"]):
        p.label(x0 + w / 2 + (w + gap) * j, 3.8, txt, 10, ink, True, "center")
    for j, id in enumerate(sel):
        a = (new == id) & (old == 0)
        coverage = g["reference_fraction"][a].mean()
        y, x = np.where(new == id)
        n = int(np.ceil(max(np.ptp(x) + 1, (np.ptp(y) + 1) * 1.23) * 1.27))
        n = 11 * int(np.ceil(n / 11))
        h = 9 * n // 11
        cy, cx = (
            int((y.max() + y.min() + 1 - h) // 2),
            int((x.max() + x.min() + 1 - n) // 2),
        )
        sl = np.s_[cy : cy + h, cx : cx + n]
        assert a[sl].sum() == a.sum()
        yp = 8 + (height + 2.2) * j
        yc = yp + height / 2
        anchor = x0 - 3.2
        p.label(
            anchor,
            yc - 9,
            "(" + chr(97 + j) + ")  ID " + str(id),
            9.2,
            ink,
            True,
            "right",
        )
        p.label(anchor, yc - 2.2, f"+{int(a.sum())} cells", 8.5, align="right")
        p.label(anchor, yc + 3.1, f"{100 * coverage:.2f}% cover", 8.2, align="right")
        p.label(
            anchor, yc + 8.4, "Unpaired" if j < 3 else "Ref. 415", 8.2, align="right"
        )
        yy, xx = np.where(a)
        zn = 11 * int(np.ceil(max(np.ptp(xx) + 4, (np.ptp(yy) + 4) * 11 / 9) / 11))
        zh = zn * 9 // 11
        zy, zx = (
            int((yy.max() + yy.min() + 1 - zh) // 2),
            int((xx.max() + xx.min() + 1 - zn) // 2),
        )
        assert cy <= zy <= cy + h - zh and cx <= zx <= cx + n - zn
        for b in range(3):
            ax = p.axes(x0 + (w + gap) * b, yp, w, height, False)
            original = (cy, cx, h, n, sl)
            if b == 1:
                cy, cx, h, n = zy, zx, zh, zn
                sl = np.s_[cy : cy + h, cx : cx + n]
                assert a[sl].sum() == a.sum()
            ax.add_patch(Rectangle((0, 0), n, h, fc="#f6f7f5", lw=0.4, ec="#aebcbd"))
            src = (old if b < 2 else new)[sl]
            polygons(
                ax, ((src > 0) & (src != id)).astype(int), "#cdd7d8", "white", 1, 0.45
            )
            polygons(
                ax,
                (src == id).astype(int),
                "#315f82" if b != 1 else "#aec3d2",
                "white",
                1,
                0.45,
            )
            if b == 1:
                yy, xx = np.where(a[sl])
                for row, col in zip(yy, xx):
                    frac = g["reference_fraction"][cy + row, cx + col]
                    color = frac * np.array(to_rgb("#077569")) + (1 - frac) * np.array(
                        to_rgb("#db743b")
                    )
                    ax.add_patch(
                        Rectangle((col, row), 1, 1, fc=color, ec="white", lw=0.25)
                    )
            if b == 0:
                for color, thick, ls in [("white", 1.4, "-"), (INK, 0.8, (0, (3, 2)))]:
                    ax.add_patch(
                        Rectangle(
                            (zx - cx, zy - cy),
                            zn,
                            zh,
                            ec=color,
                            fc="none",
                            lw=thick,
                            ls=ls,
                            zorder=6,
                        )
                    )
            if b == 2:
                polygons(ax, a[sl].astype(int), "#1c9582", "none", 1, 0)
                if j == 3:
                    polygons(
                        ax, (pair[sl] >= 0.5).astype(int), "none", "#70294b", 0, 0.92
                    )
            if b in (0, 1):
                mtr = next(i for i in [50, 25, 10] if i / 5 <= 0.34 * n)
                # Keep scale bars out of the displayed receiving geometry and additions.
                occ = (src == id) | a[sl]
                if b == 0:
                    occ[zy - cy : zy - cy + zh, zx - cx : zx - cx + zn] = True
                plate = max(0.21, mtr / 5 / n + 0.06)
                offsets = [
                    (0.015, 0.79),
                    (0.585, 0.79),
                    (0.31, 0.79),
                    (0.42, 0.79),
                    (0.015, 0.01),
                    (0.585, 0.01),
                ]

                def conflict(t):
                    x0, y0 = t
                    r = np.s_[
                        int(h * y0) : int(np.ceil(h * (y0 + 0.20))),
                        int(n * x0) : int(np.ceil(n * (x0 + plate))),
                    ]
                    return int(occ[r].sum()) * 200 + int((src[r] > 0).sum())

                ox, oy = min(offsets, key=conflict)
                left = (ox + 0.03) * n
                ax.add_patch(
                    Rectangle(
                        (ox * n, oy * h),
                        plate * n,
                        0.20 * h,
                        fc="white",
                        alpha=0.9,
                        lw=0,
                    )
                )
                ax.plot(
                    [left, left + mtr / 5],
                    [(oy + 0.154) * h] * 2,
                    color=ink,
                    lw=1.1,
                    solid_capstyle="butt",
                )
                ax.text(
                    left, (oy + 0.131) * h, str(mtr) + " m", va="bottom", fontsize=8
                )
            ax.set(xlim=(0, n), ylim=(h, 0), aspect="equal")
            cy, cx, h, n, sl = original
    legends(p, x0 + (3 * w + 2 * gap) / 2, bottom + 5.5)
    p.export()


if __name__ == "__main__":
    with np.load(E / "UAV3.npz") as g:
        recovery(g)
        render7(g["valid"], g["reference_fraction"], {k: g[k] for k in models})
