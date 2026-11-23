"""Epoch snapshots and the training report. Captures only selected validation rows."""

import argparse
import json
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from ..runtime import capture_rng, restore_rng, write_json
from .latent import generate_prior
from .plots import Page, field, finish, gallery, link, mosaic, plt, selection, table


class TrainingReport:
    def __init__(self, output, dataset, count, seed, resume, completed_epochs, quick):
        self.root = output / "report"
        self.page = Page(self.root, "LWD VAE 微调 · 验证报告")
        self.ds, self.count, self.seed, self.quick = dataset, count, seed, quick
        self.indices = selection(dataset.metadata[:count], 9, seed)
        self.ids = [dataset.metadata[i]["sample_id"] for i in self.indices]
        self.times, self.errors = {}, {}
        if resume:
            old = Path(resume).resolve().parents[1] / "report"
            if (old / "data/selection.json").is_file():
                prev = json.loads((old / "data/selection.json").read_text())
                if prev["ids"] == self.ids and prev["seed"] == seed:
                    for kind, folder in (("data", self.page.data), ("figures", self.page.fig)):
                        for p in (old / kind).glob("epoch_*"):
                            epoch = p.stem.split("_")[1]
                            if epoch.isdigit() and int(epoch) <= completed_epochs:
                                shutil.copy2(p, folder / p.name)
                    prior = old / "data/fixed_prior.npy"
                    if prior.is_file():
                        shutil.copy2(prior, self.page.data / prior.name)
        write_json(
            self.page.data / "selection.json",
            dict(
                ids=self.ids,
                indices=self.indices,
                seed=seed,
                split="val",
                evaluated=count,
                available=len(dataset),
                grid=dataset.config["grid"],
            ),
        )

    def capture(self):
        return dict.fromkeys(self.indices)

    def guarded(self, name, fn, *args):
        before = time.monotonic()
        rng = capture_rng()
        try:
            fn(*args)
        except Exception as err:
            plt.close("all")
            self.errors[name] = str(err)
            warnings.warn(f"Diagnostic {name} failed: {err}")
        finally:
            restore_rng(rng)
        self.times[name] = time.monotonic() - before
        try:
            write_json(self.page.data / "status.json", dict(errors=self.errors, seconds=self.times))
        except OSError as err:
            warnings.warn(f"Could not write diagnostic status: {err}")

    @torch.no_grad()
    def snapshot(self, epoch, captured, model, device):
        ds = self.ds
        original, estimate = map(np.stack, zip(*(captured[i] for i in self.indices)))
        shape = (model.spec["latent_channels"], ds.nz // 8, ds.ny // 8)
        codes, prior = generate_prior(model, shape, 16, ds.log10_bounds, device, self.seed)
        stem = f"epoch_{epoch:04d}"
        np.savez_compressed(
            self.page.data / (stem + ".npz"), truth=original, prediction=estimate, prior=prior, ids=self.ids
        )
        if not (self.page.data / "fixed_prior.npy").exists():
            np.save(self.page.data / "fixed_prior.npy", codes)
        gallery(
            self.page.fig / (stem + ".png"), original, estimate, self.ids, ds.config["grid"], ds.log10_bounds
        )
        mosaic(
            self.page.fig / (stem + "_prior.png"),
            prior,
            ds.log10_bounds,
            f"Epoch {epoch} | fixed prior draws",
        )

    def overview(self, initial, history, best_epoch, validation=None):
        page = self.page
        page.parts = []
        latest = history[-1]["epoch"] if history else 0
        best = next((r for r in history if r["epoch"] == best_epoch), None)
        series = [dict(epoch=0, **initial), *history]
        write_json(page.data / "learning.json", series)
        page.section(
            "微调是否改善了重构？",
            f"验证 {self.count} / {len(self.ds)} 幅；起始、最佳和最近一轮使用同一验证范围。"
            + (
                " 最佳训练轮仍未超过起始模型。"
                if best and best["val_rmse_log10"] >= initial["val_rmse_log10"]
                else ""
            ),
            table(
                ["阶段", "轮次", "RMSE", "MAE", "越界比例"],
                [
                    (k, r["epoch"], r["val_rmse_log10"], r["val_mae_log10"], r["val_out_of_bounds_fraction"])
                    for k, r in (("微调前", series[0]), ("最佳轮", best), ("最近一轮", series[-1]))
                    if r
                ],
            ),
        )
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
        for key in ("val_rmse_log10", "val_mae_log10"):
            axes[0].plot([r["epoch"] for r in series], [r[key] for r in series], "o-", label=key)
        if best:
            axes[0].plot(best_epoch, best["val_rmse_log10"], "*", ms=15, label="best")
        axes[0].legend()
        axes[0].set_ylabel("Validation log10 error")
        for key in ("train_loss", "train_pixel", "train_weighted_feature", "train_weighted_kl"):
            axes[1].plot([r["epoch"] for r in history], [r[key] for r in history], "o-", label=key)
        axes[1].legend()
        axes[1].set(xlabel="Epoch", ylabel="Training loss terms")
        finish(fig, page.fig / "learning.png")
        page.section(
            "学习曲线",
            "上图为后验均值重构的验证误差，下图为真正参与优化的损失和加权分量。",
            page.image("learning.png", "完整曲线") + link("data/learning.json", "逐轮数值"),
        )
        if validation:
            page.section(
                "最佳模型的地层与潜空间验收",
                "依次查看薄层剖面、潜变量投影散点和局部敏感度。",
                link(validation, "打开最佳模型验证图表"),
            )
        files = sorted(page.data.glob("epoch_*.npz"))
        chosen = [("真值", None), ("第 0 轮", 0), ("最佳轮", best_epoch), ("最近一轮", latest)]
        if files:
            fig, axes = plt.subplots(
                len(self.ids), 4, figsize=(11, 2.6 * len(self.ids)), squeeze=False, layout="constrained"
            )
            for column, (name, epoch) in enumerate(chosen):
                src = files[-1] if column == 0 else page.data / f"epoch_{epoch:04d}.npz"
                if src.exists():
                    with np.load(src) as bank:
                        values = bank["truth" if column == 0 else "prediction"]
                        for ax, value in zip(axes[:, column], values):
                            field(ax, value, self.ds.config["grid"], self.ds.log10_bounds)
                else:
                    for ax in axes[:, column]:
                        ax.text(0.5, 0.5, "Not recorded", ha="center")
                        ax.set_axis_off()
                axes[0, column].set_title(("Truth", "Initial", "Best", "Latest")[column])
            for ax, id_ in zip(axes[:, 0], self.ids):
                ax.set_ylabel(id_ + "\nz (ft)")
            finish(fig, page.fig / "comparison.png")
            items = [
                page.image(
                    "comparison.png", "同一样本在初始、最佳与最近一轮的表现；缺少的历史快照标为未记录。"
                )
            ]
            for f in files:
                items.append(
                    " · ".join(
                        [
                            link("figures/" + f.stem + ".png", f.stem + " 重构与误差"),
                            link("figures/" + f.stem + "_prior.png", "固定先验生成"),
                            link("data/" + f.name, "数组"),
                        ]
                    )
                )
            page.section("固定地层的演变", "物性色标和 ±0.3 误差范围跨轮固定。", "<br>".join(items))
        if self.errors:
            page.section("未完成的诊断", "已保留可用图表。", table(["步骤", "信息"], self.errors.items()))
        page.section(
            "数据与耗时",
            "",
            link("data/selection.json", "样本选择") + " · " + link("data/status.json", "开销及状态"),
        )
        page.save()

    def final(self, checkpoint, device, initial, history, best_epoch, batch_size):
        from ..evaluate_checkpoint import run

        args = argparse.Namespace(
            dataset=self.ds.root,
            checkpoint=checkpoint,
            output=self.root / "validation",
            splits=["val"],
            device=str(device),
            batch_size=batch_size,
            workers=0,
            max_samples=self.count,
            save_reconstructions=False,
            no_plots=True,
            report=True,
            report_quick=self.quick,
        )
        run(args)
        self.overview(initial, history, best_epoch, "validation/report/val/index.html")
