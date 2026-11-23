"""Offline HTML and annotated Matplotlib panels. Figures use physical log10ρ."""

import os
import tempfile
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def table(headers, rows):
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.4g}"
        return escape(str(value))

    head = "".join(f"<th>{cell(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def link(path, title):
    return f'<a href="{escape(str(path), quote=True)}">{escape(str(title))}</a>'


class Page:
    def __init__(self, root, title):
        self.root = Path(root)
        self.fig = self.root / "figures"
        self.data = self.root / "data"
        for folder in (self.fig, self.data):
            folder.mkdir(exist_ok=True, parents=True)
        self.title = title
        self.parts = []

    def section(self, name, description, content=""):
        self.parts.append(f"<section><h2>{escape(name)}</h2><p>{escape(description)}</p>{content}</section>")

    def image(self, filename, caption):
        src = "figures/" + filename
        return f'<figure><a href="{src}"><img loading="lazy" src="{src}" alt="{escape(caption)}"></a><figcaption>{escape(caption)}</figcaption></figure>'

    def save(self):
        css = """body{max-width:1100px;margin:auto;padding:2rem;font:16px/1.6 system-ui;color:#182e38}
        h1,h2{line-height:1.27}section{border-top:1px solid #becdd0;padding:1rem 0}a{color:#016070}
        img{max-width:100%;height:auto}figure{margin:1rem 0}figcaption{color:#456}table{border-collapse:collapse}
        td,th{text-align:left;padding:.25rem .7rem;border-bottom:1px solid #dae2e5}details{margin:.5rem 0}"""
        html = (
            f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{escape(self.title)}</title><style>{css}</style><main><h1>{escape(self.title)}</h1>"
            + "".join(self.parts)
            + "</main></html>"
        )
        with tempfile.NamedTemporaryFile(mode="w", dir=self.root, encoding="utf8", delete=False) as handle:
            handle.write(html)
        os.replace(handle.name, self.root / "index.html")


def finish(fig, path):
    try:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    finally:
        plt.close(fig)


def field(ax, data, grid, bounds, *, error=False):
    extent = [*grid["y_bounds_ft"], *reversed(grid["z_bounds_ft"])]
    cmap = plt.get_cmap("RdBu_r" if error else "viridis").copy()
    cmap.set_under("#1b154e")
    cmap.set_over("#e45b99")
    lo, hi = (-0.3, 0.3) if error else bounds
    pic = ax.imshow(
        data,
        extent=extent,
        aspect="equal",
        origin="upper",
        interpolation="nearest",
        cmap=cmap,
        vmin=lo,
        vmax=hi,
    )
    ax.set(xlabel="y (ft)", ylabel="z (ft, down)")
    return pic


def gallery(path, true, pred, ids, grid, bounds):
    fig, axes = plt.subplots(len(ids), 3, figsize=(10, 3.1 * len(ids)), squeeze=False, layout="constrained")
    for row, actual, estimate, label in zip(axes, true, pred, ids):
        diff = estimate - actual
        img = field(row[0], actual, grid, bounds)
        field(row[1], estimate, grid, bounds)
        err = field(row[2], diff, grid, bounds, error=True)
        row[0].set_title(str(label), fontsize=9)
        row[1].set_title(f"Reconstruction | RMSE {np.sqrt(np.mean(diff**2)):.3g}")
        row[2].set_title(f"Pred - truth | beyond ±0.3: {np.mean(np.abs(diff) > 0.3):.1%}")
    fig.colorbar(
        img,
        ax=axes[:, :2].ravel().tolist(),
        location="bottom",
        shrink=0.65,
        extend="both",
        label="log10 resistivity (ohm m)",
    )
    fig.colorbar(
        err, ax=axes[:, 2].tolist(), location="bottom", shrink=0.8, extend="both", label="signed log10 error"
    )
    finish(fig, path)


def mosaic(path, images, bounds, title, labels=None):
    columns = min(4, len(images))
    rows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(2.6 * columns, 2.6 * rows), squeeze=False, layout="constrained"
    )
    for i, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if i < len(images):
            img = ax.imshow(
                images[i],
                origin="upper",
                interpolation="nearest",
                vmin=bounds[0],
                vmax=bounds[1],
                cmap="viridis",
            )
            if labels:
                ax.set_title(labels[i], fontsize=9)
    fig.colorbar(img, ax=axes.ravel().tolist(), shrink=0.6, label="log10 resistivity", extend="both")
    fig.suptitle(title)
    finish(fig, path)


def selection(records, limit, seed):
    """Cover overlapping v4 tags, then fill the remaining slots without duplicates."""
    from ..generation import TAGS

    order = np.random.default_rng(seed).permutation(len(records)).tolist()
    picked = []
    for tag in TAGS:
        for i in order:
            if tag in records[i].get("tags", []) and i not in picked:
                picked.append(i)
                break
        if len(picked) >= limit:
            break
    return (picked + [i for i in order if i not in picked])[:limit]


PHYSICS = "物理响应与反演待验证。接入同一井轨迹、工具倾角及仪器配置下的 Hyy/Hzz 实部和虚部，再以观测噪声白化残差。完整反演需相同观测和预算下的模型误差、数据拟合及耗时。"
