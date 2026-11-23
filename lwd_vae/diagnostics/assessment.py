"""Accumulate report data alongside the ordinary, deterministic evaluation pass."""

import time
import warnings
from collections import defaultdict

import numpy as np

from ..runtime import write_json
from . import latent
from .geometry import Geometry, describe
from .plots import (
    PHYSICS,
    Page,
    field,
    finish,
    gallery,
    link,
    mosaic,
    plt,
    selection,
    table,
)


class ImageStats:
    def __init__(self, bounds, shape):
        lo, hi = bounds
        self.edges = [
            np.linspace(lo, hi, 65),
            np.linspace(lo - hi, hi - lo, 65),
            np.linspace(lo - hi, hi - lo, 65),
        ]
        self.hist = np.zeros((3, 66), dtype=np.int64)
        self.sum = np.zeros(shape)
        self.squares = np.zeros(shape)
        self.count = 0

    def add(self, batch):
        batch = np.asarray(batch, dtype=float)
        self.count += len(batch)
        self.sum += batch.sum(axis=0)
        self.squares += np.square(batch).sum(axis=0)
        for bins, row, values in zip(
            self.edges, self.hist, (batch, np.diff(batch, axis=2), np.diff(batch, axis=1))
        ):
            row[1:-1] += np.histogram(values, bins=bins)[0]
            row[0] += np.count_nonzero(values < bins[0])
            row[-1] += np.count_nonzero(values > bins[-1])

    def maps(self):
        mean = self.sum / self.count
        return mean, np.sqrt(np.maximum(self.squares / self.count - mean**2, 0))


def group_quantiles(rows):
    groups = defaultdict(list)
    for r in rows:
        for name in ["all", "contrast/" + r["contrast_class"], "dip/" + r["dip_class"]] + [
            "tag/" + tag for tag in r["tags"].split(";") if tag
        ]:
            groups[name].append(r["rmse_log10"])
    return {k: describe(v) for k, v in sorted(groups.items())}


class SplitReport:
    def __init__(self, parent, ds, count, quick, source):
        self.page = Page(parent / ds.split, "LWD VAE 验收 · " + ds.split)
        self.ds, self.count, self.quick = ds, count, quick
        self.seed = source["diagnostic_seed"]
        self.fixed = selection(ds.metadata[:count], 9, self.seed)
        self.examples = {}
        self.worst = []
        self.covered = np.zeros(3, dtype=np.int64)
        self.cells = 0
        self.geometry = Geometry(ds.config["grid"])
        self.errors = {}
        self.rng = np.random.default_rng(self.seed)
        self.moments = {}
        self.source = {
            **source,
            "split": ds.split,
            "evaluated": count,
            "available": len(ds),
            "seed": self.seed,
            "grid": ds.config["grid"],
            "quick": quick,
            "image_limits_log10": ds.log10_bounds,
            "error_limits_log10": [-0.3, 0.3],
        }
        self.page.section(
            "本次评价",
            f"数据划分 {ds.split}，评价 {count} / {len(ds)} 个样本。"
            f"使用第 {source['epoch']} 轮权重，模式 {source['purpose']}。",
            link("data/provenance.json", "权重、样本范围与绘图设置"),
        )
        if ds.split == "val":
            self.stats = {
                k: ImageStats(ds.log10_bounds, ds.image_shape[-2:]) for k in ("truth", "reconstructed")
            }

    def add(self, truth, pred, q, rows, start):
        truth, pred = truth[:, 0], pred[:, 0]
        diff = np.abs(pred - truth)
        for i, factor in enumerate((1.1, 1.25, 2)):
            self.covered[i] += np.count_nonzero(diff <= np.log10(factor))
        self.cells += diff.size
        for n, (a, b, row) in enumerate(zip(truth, pred, rows)):
            i = n + start
            self.geometry.observe(a, b, self.ds.metadata[i])
            self.worst.append((row["rmse_log10"], i))
            self.worst.sort(key=lambda x: (-x[0], x[1]))
            self.worst = self.worst[:3]
            keep = set(self.fixed) | {j for _, j in self.worst}
            if i in keep:
                self.examples[i] = (a.copy(), b.copy())
            for discarded in self.examples.keys() - keep:
                del self.examples[discarded]
        if self.ds.split == "val":
            self.stats["truth"].add(truth)
            self.stats["reconstructed"].add(pred)
            mu = q.mean.detach().cpu().double().numpy()
            logvar = q.logvar.detach().cpu().double().numpy()
            var = np.exp(logvar)
            for k, arr in (
                ("mu", mu),
                ("mu2", mu**2),
                ("variance", var),
                ("kl", 0.5 * (mu**2 + var - 1 - logvar)),
            ):
                self.moments[k] = self.moments.get(k, 0) + arr.sum(axis=0)
            sample = mu + np.sqrt(var) * self.rng.standard_normal(mu.shape)
            if not hasattr(self, "latent_hist"):
                self.latent_hist = np.zeros(82, dtype=np.int64)
            self.latent_hist += np.bincount(
                np.searchsorted(np.linspace(-8, 8, 81), sample.ravel()), minlength=82
            )

    def reconstruct(self, rows, overall):
        page = self.page
        quantiles = group_quantiles(rows)
        coverage = self.covered / self.cells
        write_json(
            page.data / "reconstruction.json",
            dict(
                overall=overall,
                groups=quantiles,
                factors=[1.1, 1.25, 2],
                fraction=coverage.tolist(),
                pixels=self.cells,
            ),
        )
        metrics = [
            ("整体 RMSE · log₁₀ρ", "rmse_log10"),
            ("MAE · log₁₀ρ", "mae_log10"),
            ("线性电阻率相对 L2", "mean_relative_rho_l2"),
            ("相邻网格差值 MAE", "edge_mae_log10_per_cell"),
            ("物理越界比例", "out_of_bounds_fraction"),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(11, max(4, 0.3 * len(quantiles))), layout="constrained")
        for i, (k, g) in enumerate(quantiles.items()):
            axes[0].plot([g["median"], g["p95"]], [i, i], color="#70a5ac")
            for stat, mark in (("median", "o"), ("p90", "|"), ("p95", "x")):
                axes[0].plot(g[stat], i, mark, color="#075869", label=stat if i == 0 else None)
        axes[0].set_yticks(range(len(quantiles)), [f"{k}  n={v['n']}" for k, v in quantiles.items()])
        axes[0].set_xlabel("Per-model RMSE (log10 resistivity)")
        axes[0].legend()
        axes[1].plot([1.1, 1.25, 2], coverage, "o-")
        axes[1].set(xlabel="Allowed resistivity factor", ylabel="Fraction of all cells", ylim=(-0.03, 1.06))
        for x, y in zip([1.1, 1.25, 2], coverage):
            axes[1].annotate(f"{y:.1%}", (x, y), xytext=(0, 5), textcoords="offset points", ha="center")
        finish(fig, page.fig / "errors.png")
        page.section(
            "哪类地层最难？",
            "左图每幅地层计一次，标签组允许重叠。右图每格计一次，例如 1.25 表示预测值与真值相差在 1.25 倍内。",
            table(["整组指标", "数值"], [(name, overall.get(key)) for name, key in metrics])
            + page.image("errors.png", "误差分位数与电阻率倍数覆盖率")
            + link("data/reconstruction.json", "绘图数值"),
        )
        for name, ids in (("typical", self.fixed), ("worst", [i for _, i in self.worst])):
            labels = [rows[i]["sample_id"] + " " + rows[i]["tags"] for i in ids]
            a, b = map(np.stack, zip(*(self.examples[i] for i in ids)))
            np.savez_compressed(page.data / (name + ".npz"), ids=labels, truth=a, prediction=b)
            gallery(page.fig / (name + ".png"), a, b, labels, self.ds.config["grid"], self.ds.log10_bounds)
        page.section(
            "代表样本与最差样本",
            "第一组按固定种子覆盖可用标签；第二组按逐样本 RMSE 降序。真值、重构同色标，误差固定 ±0.3。",
            page.image("typical.png", "标签代表样本")
            + page.image("worst.png", "RMSE 最高的三个样本（不足三个时显示全部）"),
        )

    def profiles(self):
        geo, page = self.geometry, self.page
        data = geo.summary()
        write_json(page.data / "geometry.json", data)
        note = (
            f"可评价 {data['eligible']} / {data['evaluated']} 幅；使用两个可见岩性端元的中点，排除流体改性。"
        )
        detail = table(
            ["界面数", "匹配", "漏检", "多检", "绝对偏移中位数 (in)", "绝对偏移 P95 (in)"],
            [
                (
                    data["true_edges"],
                    data["matched"],
                    data["missed_edges"],
                    data["extra_edges"],
                    data["abs_offset_in"]["median"],
                    data["abs_offset_in"]["p95"],
                )
            ],
        )
        detail += table(
            ["真值格数", "层段", "漏检比例", "厚度有符号误差中位数 (in)", "对比保留比中位数"],
            [
                (
                    k,
                    v["total"],
                    v["missed_fraction"],
                    v["signed_thickness_error_in"]["median"],
                    v["contrast_ratio"]["median"],
                )
                for k, v in data["layers"].items()
            ],
        )
        if data["true_edges"]:
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
            radii = [3, 6, 9]
            recall = [data["recall_by_radius_in"][str(r)] for r in radii]
            axes[0].plot(radii, recall, "o-")
            axes[0].set(
                xticks=radii, ylim=(0, 1.12), xlabel="Matching radius (in)", ylabel="Matched / true edges"
            )
            for radius, fraction in zip(radii, recall):
                axes[0].annotate(
                    f"{fraction:.1%}",
                    (radius, fraction),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                )
            for j, (group, bed) in enumerate(data["layers"].items()):
                if bed["total"]:
                    fraction = bed["missed_fraction"]
                    axes[1].bar(j, fraction, color="#31868a")
                    axes[1].text(
                        j, fraction + 0.02, f"{bed['missed']}/{bed['total']}", ha="center", fontsize=8
                    )
                else:
                    axes[1].text(j, 0.05, "n/a", ha="center")
            axes[1].set(
                xticks=[0, 1, 2],
                xticklabels=list(data["layers"]),
                ylim=(0, 1.18),
                xlabel="True bed thickness (cells)",
                ylabel="Missed / complete true beds",
            )
            finish(fig, page.fig / "geometry.png")
            detail += page.image("geometry.png", "左为界面检出率，右为各真值层厚组的漏检数／可评价层段数。")
        if geo.profile is not None:
            a, b, col, name, threshold, top, picked = geo.profile
            grid = self.ds.config["grid"]
            nz, ny = a.shape
            low, high = grid["z_bounds_ft"]
            depths = 12 * low + (np.arange(nz) + 0.5) * geo.dz
            y = grid["y_bounds_ft"][0] + (col + 0.5) * np.ptp(grid["y_bounds_ft"]) / ny
            fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
            for ax, img, title in zip(axes[:2], (a, b), ("Truth", "Reconstruction")):
                field(ax, img, grid, self.ds.log10_bounds)
                ax.axvline(y, color="white", ls="--")
                ax.set_title(title)
            axes[2].plot(a[:, col], depths, label="truth")
            axes[2].plot(b[:, col], depths, "--", label="reconstruction")
            axes[2].axvline(threshold, ls=":", color="gray")
            for pos in top:
                axes[2].axhline(depths[0] + pos * geo.dz, color="C0", alpha=0.4)
            for pos in picked:
                axes[2].axhline(depths[0] + pos * geo.dz, color="C1", alpha=0.4, ls="--")
            axes[2].set(xlabel="log10 resistivity", ylabel="Depth (in)", ylim=(12 * high, 12 * low))
            axes[2].legend()
            fig.suptitle(f"{name} | y={y:.2f} ft")
            finish(fig, page.fig / "profile.png")
            np.savez_compressed(
                page.data / "profile.npz",
                sample_id=name,
                truth=a,
                prediction=b,
                col=col,
                depth_in=depths,
                threshold=threshold,
                true_edges=top,
                predicted_edges=picked,
            )
            detail += page.image("profile.png", "同一位置的垂向曲线与可配对薄层上下界")
        else:
            note += " 此划分或限量子集中无完整可展示的两端元层段。"
        page.section(
            "层界移动了，还是薄层变薄了？",
            note + " 正偏移表示向下，匹配半径为 6 inch。漏检率以真值层段数为分母。",
            detail + link("data/geometry.json", "含 3、6、9 inch 搜索半径的结果"),
        )

    def distributions(self, model, device):
        ds, page = self.ds, self.page
        shape = self.moments["mu"].shape
        codes, prior = latent.generate_prior(
            model, shape, 8 if self.quick else 256, ds.log10_bounds, device, self.seed
        )
        self.stats["prior"] = ImageStats(ds.log10_bounds, ds.image_shape[-2:])
        self.stats["prior"].add(prior)
        mosaic(page.fig / "prior.png", prior[:16], ds.log10_bounds, "Fixed normal prior")
        fig, axes = plt.subplots(3, 3, figsize=(11, 9), layout="constrained")
        save = {"prior_codes": codes, "displayed_prior": prior[:16]}
        for k, stats in self.stats.items():
            for j, (counts, edges) in enumerate(zip(stats.hist, stats.edges)):
                axes[0, j].stairs(counts[1:-1] / counts.sum(), edges, label=k)
                save[k + "_hist"] = stats.hist
                save["bins_" + str(j)] = edges
            save[k + "_mean"], save[k + "_sd"] = stats.maps()
        maxsd = max(s.max() for k, s in save.items() if k.endswith("_sd"))
        for j, k in enumerate(self.stats):
            for r, suffix, lim in ((1, "_mean", ds.log10_bounds), (2, "_sd", (0, max(maxsd, 1e-8)))):
                im = field(axes[r, j], save[k + suffix], ds.config["grid"], lim)
                axes[r, j].set_title(k + suffix)
                fig.colorbar(im, ax=axes[r, j], shrink=0.65)
        for ax, title in zip(
            axes[0], ("log10 resistivity", "Horizontal differences", "Vertical differences")
        ):
            ax.set(xlabel=title, ylabel="Fraction per bin")
            ax.legend(fontsize=8)
        finish(fig, page.fig / "coverage.png")
        np.savez_compressed(page.data / "generation.npz", **save)
        page.section(
            "随机生成的地层覆盖了哪些变化？",
            f"固定先验生成 {len(prior)} 幅。比较验证真值、重构和先验的物性及空间差分；均值和标准差图显示偏好的地层位置。",
            page.image("prior.png", "标准高斯输入生成的前若干幅")
            + page.image("coverage.png", "三组空间统计，直方图两端越界计数保存在数据文件"),
        )
        mu, mu2, var, kl = [self.moments[k] / self.count for k in ("mu", "mu2", "variance", "kl")]
        variance = np.maximum(mu2 - mu**2, 0)
        fig, axes = plt.subplots(2, len(mu), figsize=(2.6 * len(mu), 5), squeeze=False, layout="constrained")
        for row, values, label in zip(axes, (kl, variance), ("Mean KL", "Var of mu")):
            for c, ax in enumerate(row):
                pic = ax.imshow(values[c], vmin=0, vmax=max(values.max(), 1e-8))
                ax.set_title(f"{label} | ch {c}")
            fig.colorbar(pic, ax=list(row))
        finish(fig, page.fig / "channels.png")
        bins = np.linspace(-8, 8, 81)
        fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
        ax.stairs(
            self.latent_hist[1:-1] / self.latent_hist.sum() / np.diff(bins),
            bins,
            label="Aggregated posterior",
        )
        ax.plot(bins, np.exp(-0.5 * bins**2) / np.sqrt(2 * np.pi), label="Normal prior")
        ax.set(xlabel="Sampled z", ylabel="Density")
        ax.legend()
        finish(fig, page.fig / "aggregate.png")
        np.savez_compressed(
            page.data / "latent_stats.npz",
            mean_mu=mu,
            variance_mu=variance,
            mean_var=var,
            mean_kl=kl,
            second_moment=mu2 + var,
            hist=self.latent_hist,
            bins=bins,
        )
        page.section(
            "哪些潜位置携带地层信息？",
            f"实测潜张量 {tuple(shape)}，共 {mu.size} 个位置；"
            f"均值跨样本方差超过 0.01 的有 {int((variance > 0.01).sum())} 个。直方图使用含后验方差的采样。",
            page.image("channels.png", "逐位置 KL 与均值方差")
            + page.image("aggregate.png", "聚合后验的边缘分布"),
        )

    def render(self, model, device, rows, overall):
        page = self.page
        write_json(page.data / "provenance.json", self.source)
        deep = selection(self.ds.metadata[: self.count], 2 if self.quick else 32, self.seed)
        deep.sort(key=lambda i: not bool({"fault", "pinchout"} & set(self.ds.metadata[i].get("tags", []))))
        tasks = [
            ("重构", self.reconstruct, (rows, overall)),
            ("几何", self.profiles, ()),
            (
                "后验重构",
                latent.posterior_examples,
                (page, model, self.ds, self.fixed, device, 4 if self.quick else 16, self.seed),
            ),
        ]
        if self.ds.split == "val":
            tasks.extend(
                [
                    ("生成与潜通道", self.distributions, (model, device)),
                    ("插值", latent.interpolation, (page, model, self.ds, self.count, device, self.seed)),
                    (
                        "潜变量投影",
                        latent.projection,
                        (page, model, self.ds, deep, device, 3 if self.quick else 500, self.seed),
                    ),
                    (
                        "局部敏感度",
                        latent.sensitivity,
                        (page, model, self.ds, deep, device, 1 if self.quick else 4, self.seed),
                    ),
                ]
            )
        timing = {}
        for label, fn, args in tasks:
            start = time.monotonic()
            try:
                fn(*args)
            except Exception as err:
                plt.close("all")
                self.errors[label] = str(err)
                warnings.warn(f"{label}: {err}")
                page.section(label + " · 未完成", str(err))
            timing[label] = time.monotonic() - start
            page.save()
        write_json(page.data / "status.json", dict(errors=self.errors, seconds=timing))
        page.section("物理响应与反演", PHYSICS)
        page.section(
            "绘图数据",
            "每组文件包含本页使用的数值或图像数组。",
            " · ".join(link("data/" + p.name, p.name) for p in sorted(page.data.iterdir())),
        )
        page.save()
