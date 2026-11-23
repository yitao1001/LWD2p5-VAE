"""Measurements on a frozen decoder, with dedicated random draws."""

import time

import numpy as np
import torch

from ..runtime import write_json
from .plots import field, finish, mosaic, plt


def noise(shape, rng, device):
    return torch.from_numpy(rng.standard_normal(tuple(shape), dtype=np.float32)).to(device)


def physical(x, bounds):
    return bounds[0] + (x + 1) * ((bounds[1] - bounds[0]) / 2)


def images(x, bounds):
    return physical(x.detach().cpu().float().numpy()[:, 0], bounds)


def optimize_codes(decode, target, initial, steps):
    """Batched independent Adam fits. Keep the best iterate per sample, including step zero."""
    z = initial.detach().clone().requires_grad_(True)
    optim = torch.optim.Adam([z], lr=0.01)
    best = torch.full((len(z),), float("inf"), device=z.device)
    best_z = initial.detach().clone()
    history = []
    with torch.enable_grad():
        for step in range(steps + 1):
            actual = decode(z)
            mse = (actual - target).square().flatten(1).mean(1)
            detached = mse.detach()
            if not torch.isfinite(detached).all():
                raise FloatingPointError("Nonfinite latent projection")
            history.append(detached.sqrt())
            improved = detached < best
            best = torch.minimum(detached, best)
            best_z[improved] = z.detach()[improved]
            if step < steps:
                optim.zero_grad(set_to_none=True)
                (z.grad,) = torch.autograd.grad(mse.sum(), z)
                optim.step()
    return best_z, torch.stack(history, dim=1).cpu().numpy()


def projection(page, model, ds, indices, device, steps, seed):
    tic = time.monotonic()
    traces, norms = [], []
    representative = None
    ids = [ds.metadata[i]["sample_id"] for i in indices]
    for offset in range(0, len(indices), 2):
        block = indices[offset : offset + 2]
        target = torch.stack([ds[i] for i in block]).to(device)
        with torch.no_grad():
            mu = model.encode(target).mode()

        def decode(z):
            return physical(model.decode(z), ds.log10_bounds)

        target = physical(target, ds.log10_bounds)
        codes, curves = [], []
        for start in (mu, torch.zeros_like(mu)):
            solution, curve = optimize_codes(decode, target, start, steps)
            codes.append(solution)
            curves.append(curve)
        traces.append(np.stack(curves, axis=1))
        norms.append(np.stack([z.flatten(1).norm(dim=1).cpu().numpy() for z in codes], axis=1))
        if representative is None:
            pick = int(np.argmin([c[0].min() for c in curves]))
            with torch.no_grad():
                representative = (
                    torch.cat([target[:1], decode(mu[:1]), decode(codes[pick][:1])])[:, 0].cpu().numpy()
                )
    curves = np.concatenate(traces)
    norm = np.concatenate(norms)
    fitted = curves.min(axis=2)
    original = curves[:, 0, 0]
    rng = np.random.default_rng(seed)
    prior_norm = np.sqrt(rng.chisquare(mu[0].numel(), size=1000))
    elapsed = time.monotonic() - tic
    np.savez_compressed(
        page.data / "projection.npz",
        ids=ids,
        rmse=curves,
        norm=norm,
        prior_norm=prior_norm,
        sample=representative,
        starts=["encoder", "zero"],
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for j, name in enumerate(("encoder", "zero")):
        low, med, high = np.percentile(curves[:, j], [25, 50, 75], axis=0)
        axes[0].plot(med, label=name)
        axes[0].fill_between(np.arange(steps + 1), low, high, alpha=0.15)
    axes[0].set(xlabel="Adam step", ylabel="RMSE (log10 resistivity)")
    axes[0].legend()
    axes[1].scatter(original, fitted.min(axis=1))
    top = max(original.max(), fitted.min(axis=1).max(), 1e-8)
    axes[1].plot([0, top], [0, top], "k--")
    axes[1].set(xlabel="Encoder RMSE", ylabel="Best projected RMSE")
    axes[2].hist(prior_norm, bins=25, density=True, alpha=0.4, label="Normal prior")
    axes[2].plot(
        norm[np.arange(len(ids)), fitted.argmin(axis=1)], np.zeros(len(ids)), "|", label="best codes"
    )
    axes[2].set_xlabel("Latent L2 norm")
    axes[2].legend()
    finish(fig, page.fig / "projection.png")
    mosaic(
        page.fig / "projected_example.png",
        representative,
        ds.log10_bounds,
        ids[0],
        ["Truth", "Encoder", "Optimized z"],
    )
    info = dict(
        samples=len(ids),
        steps=steps,
        learning_rate=0.01,
        seconds=elapsed,
        initial_median=float(np.median(original)),
        projected_median=float(np.median(fitted.min(axis=1))),
        median_by_start=dict(encoder=float(np.median(fitted[:, 0])), zero=float(np.median(fitted[:, 1]))),
    )
    write_json(page.data / "projection.json", info)
    page.section(
        "解码器能否表达目标地层？",
        f"{len(ids)} 个验证样本，每起点 {steps} 步，耗时 {elapsed:.1f} 秒。"
        f"直接重构 RMSE 中位数 {info['initial_median']:.4g}，优化后 {info['projected_median']:.4g}。"
        "对角线下方表示本次优化找到了更接近真值的编码。本图使用已知地层。",
        page.image("projection.png", "双起点的收敛、误差与编码半径")
        + page.image("projected_example.png", ids[0]),
    )


@torch.no_grad()
def directional_change(decode, z, direction, step):
    base = decode(z)
    return torch.stack([(decode(z + sign * step * direction) - base) / step for sign in (-1, 1)])


@torch.no_grad()
def sensitivity(page, model, ds, indices, device, directions, seed):
    rng = np.random.default_rng(seed)
    slopes, maps, vectors, anchors = [], [], [], []
    steps = [0.01, 0.1, 0.5]

    def decode(z):
        return physical(model.decode(z), ds.log10_bounds)

    for i in indices:
        mu = model.encode(ds[i][None].to(device)).mode()
        prior = noise(mu.shape, rng, device)
        anchors.append(torch.cat([mu, prior]).cpu().numpy())
        v = noise((directions, *mu.shape[1:]), rng, device)
        v = v / v.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        vectors.append(v.cpu().numpy())
        both = []
        for anchor in (mu, prior):
            local = []
            for step in steps:
                delta = directional_change(decode, anchor.expand_as(v), v, step)
                local.append(delta.flatten(2).square().mean(2).sqrt().cpu().numpy())
                if i == indices[0]:
                    maps.append((delta[:, 0, 0] * step).cpu().numpy())
            both.append(local)
        slopes.append(both)
    slopes = np.asarray(slopes)  # sample, anchor, step, sign, direction
    np.savez_compressed(
        page.data / "sensitivity.npz",
        ids=[ds.metadata[i]["sample_id"] for i in indices],
        slopes=slopes,
        difference_maps=maps,
        anchors=anchors,
        directions=vectors,
        steps=steps,
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for j, ax in enumerate(axes):
        for sign, label in enumerate(("negative", "positive")):
            samples = slopes[:, j, :, sign, :].transpose(1, 0, 2).reshape(len(steps), -1)
            p10, med, p90 = np.percentile(samples, [10, 50, 90], axis=1)
            ax.plot(steps, med, marker="o", label=label)
            ax.fill_between(steps, p10, p90, alpha=0.15)
        ax.set(
            xscale="log",
            xlabel="Step along unit direction",
            ylabel="RMS change / step",
            title=["Near validation encodings", "Near prior draws"][j],
        )
        ax.legend()
    finish(fig, page.fig / "sensitivity.png")
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), layout="constrained")
    for j, step in enumerate(steps):
        for s, sign in enumerate(("-", "+")):
            pic = field(axes[s, j], maps[j][s], ds.config["grid"], ds.log10_bounds, error=True)
            axes[s, j].set_title(f"{sign}{step:g}")
    fig.colorbar(pic, ax=axes.ravel().tolist(), label="Signed change (log10 resistivity)", extend="both")
    finish(fig, page.fig / "perturbations.png")
    page.section(
        "调整潜变量时，哪些位置发生变化？",
        "同一点和同一方向配对比较正负扰动及三种步长。阴影覆盖 P10–P90。"
        "幅度反映局部敏感度；对照步长依赖性和正负扰动才能进一步解释非线性。",
        page.image("sensitivity.png", "验证编码与先验点附近的敏感度")
        + page.image("perturbations.png", "固定验证编码的有符号地层变化"),
    )


@torch.no_grad()
def posterior_examples(page, model, ds, indices, device, draws, seed):
    rng = np.random.default_rng(seed)
    results = []
    for i in indices:
        x = ds[i][None].to(device)
        q = model.encode(x)
        zs = q.mean + q.std * noise((draws, *q.mean.shape[1:]), rng, device)
        sampled = np.concatenate([images(model.decode(z), ds.log10_bounds) for z in zs.split(4)])
        results.append(
            [
                images(x, ds.log10_bounds)[0],
                images(model.decode(q.mean), ds.log10_bounds)[0],
                sampled[0],
                sampled[1],
                sampled.std(axis=0),
            ]
        )
    ids = [ds.metadata[i]["sample_id"] for i in indices]
    np.savez_compressed(page.data / "posterior_examples.npz", ids=ids, images=results, draws=draws)
    fig, axes = plt.subplots(len(ids), 5, figsize=(14, 2.7 * len(ids)), squeeze=False, layout="constrained")
    maximum = max(float(np.max(np.asarray(results)[:, 4])), 1e-8)
    for row, values, name in zip(axes, results, ids):
        for ax, value, title in zip(row[:4], values[:4], (name, "Decode mean", "Draw 1", "Draw 2")):
            p = field(ax, value, ds.config["grid"], ds.log10_bounds)
            ax.set_title(title, fontsize=9)
        s = field(row[4], values[4], ds.config["grid"], (0, maximum))
        row[4].set_title(f"SD of {draws} draws", fontsize=9)
    fig.colorbar(p, ax=axes[:, :4].ravel().tolist(), location="bottom", shrink=0.5, label="log10 resistivity")
    fig.colorbar(s, ax=axes[:, 4].tolist(), location="bottom", label="SD")
    finish(fig, page.fig / "posterior.png")
    page.section(
        "同一个地层随机重构稳定吗？",
        "标准差表示给定真值模型时的编码采样波动。反演不确定性还需要井中观测和噪声模型。",
        page.image("posterior.png", "真值、均值编码、随机重构和逐格标准差"),
    )


@torch.no_grad()
def generate_prior(model, shape, count, bounds, device, seed):
    rng = np.random.default_rng(seed)
    z = noise((count, *shape), rng, device)
    values = np.concatenate([images(model.decode(b), bounds) for b in z.split(4)])
    return z.cpu().numpy(), values


@torch.no_grad()
def interpolation(page, model, ds, count, device, seed):
    records = ds.metadata[:count]
    order = np.random.default_rng(seed).permutation(count).tolist()
    # Use shared / disjoint structural tags; trend and gradational alone do not define a family.
    tags = [set(r.get("tags", [])) - {"trend", "gradational"} for r in records]
    pairs = {}
    for n, i in enumerate(order):
        for j in order[n + 1 :]:
            if not tags[i] or not tags[j]:
                continue
            kind = "shared" if tags[i] & tags[j] else "disjoint"
            pairs.setdefault(kind, (i, j))
            if len(pairs) == 2:
                break
        if len(pairs) == 2:
            break
    if not pairs:
        page.section("编码间插值", "当前样本不足以构成有结构标签的样本对。")
        return
    grids = []
    labels = []
    id_pairs = []
    for kind, (i, j) in pairs.items():
        x = torch.stack([ds[i], ds[j]]).to(device)
        a, b = model.encode(x).mean
        weights = torch.linspace(0, 1, 7, device=device).view(-1, 1, 1, 1)
        interp = torch.lerp(a, b, weights)
        grids.append(
            np.concatenate(
                [
                    images(x[:1], ds.log10_bounds),
                    images(model.decode(interp), ds.log10_bounds),
                    images(x[1:], ds.log10_bounds),
                ]
            )
        )
        labels.append(kind)
        id_pairs.append([records[i]["sample_id"], records[j]["sample_id"]])
    np.savez_compressed(page.data / "interpolation.npz", groups=labels, pairs=id_pairs, images=grids)
    fig, axes = plt.subplots(
        len(grids), 9, figsize=(16, 2.4 * len(grids)), squeeze=False, layout="constrained"
    )
    for row, data, kind in zip(axes, grids, labels):
        for ax, img, title in zip(
            row, data, ["truth A"] + [f"{x:.2g}" for x in np.linspace(0, 1, 7)] + ["truth B"]
        ):
            ax.imshow(img, vmin=ds.log10_bounds[0], vmax=ds.log10_bounds[1], cmap="viridis")
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(kind)
    finish(fig, page.fig / "interpolation.png")
    page.section(
        "两幅地层之间如何过渡？",
        "两端放真值，中间七列是均值编码线性插值。优先展示共享和无共享结构标签的样本对。",
        page.image("interpolation.png", "编码插值及原始端点"),
    )
