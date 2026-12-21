# LWD v6 锐界面数据集

正式目录为 `datasets/lwd_v6`。可用 `reports/LWD-v6-dataset.html` 离线查看正式剖面。生成器基于 v5 归档清单和对应的 `lwd_vae/generation.py`。新版本的代码、配置和数据单独存放，旧数据集保持原样。

## 训练读取

直接将原 VAE 项目的数据路径指向 `datasets/lwd_v6`。继续使用 `LWDVAEDataset`，每个分组有原始 float32 的 `log10rho.npy` 和逐图 `metadata.jsonl`。数组轴为 N × 1 × z × y，空间尺寸 96 × 128，网格 1 英寸。电阻率抽样区间约 0.2–500 Ω·m，按固定的 log₁₀ρ 区间 [−1, 3] 归一化。验证和测试使用相同归一化。DPnP 当前默认读入区间为 [0.5, 2.0]，后续需配套适配，避免裁剪。

训练、验证、测试分别为 40,000、2,000、2,000 张，1–5 层占比分别为 5%、5%、42.5%、42.5%、5%。高对比度与大倾角各 1,000 张，2–5 层比例为 5%、45%、45%、5%，仅作分布外测试。

## 记录字段

- `v6.layers` 统计窗口内不同的地质层，不重复计断层两侧相同层号或同一层的流体分区。每层至少 128 格。单层厚层窗口沿起伏层理施加非零弱趋势，无附加构造。
- `v6.geological_column_hist` 的第 k 项（从 1 开始）给出穿过 k 个不同地质层的纵列数，合计 128。另有 `v6.column_runs` 记录含流体接触及断层重复穿越的物性单元区段数最小值、中位数和最大值。
- `v6.pace` 为 slow、medium 或 fast，占 50%、35%、15%。特征尺度取正弦波长或高斯宽度的 4 倍，分界为 18 和 9 ft。小于 6 英寸的原始层厚限于慢速组。慢速组去趋势起伏幅差为 0.5–2 英寸。
- `v6.events` 在多层样本中恰有一类或两类变化，占 60% 或 40%。起伏不计入。单一变化权重和两类变化配对权重见配置的 `v6` 段。每个构造关闭后都需改变可见单元。流体接触宽度固定为 0。地层无跨层混合。
- 生成时仅将合格样本放入指定配额。批内候选使用独立种子，`seed_sequence` 已包含候选号。回放须使用本版入口。

## 核对和复现

在 VAE 项目根目录运行。第一条命令复核全部文件和逐图摘要，另回放每组 12 个样本。第二条可生成独立副本，已存在的目的目录会被拒绝。配置由 `configs/lwd_v6.json` 和归档 v5 参数共同约束。

```bash
.venv/bin/python -B generate_lwd_v6.py verify
.venv/bin/python -B generate_lwd_v6.py full --workers 16 --output datasets/lwd_v6_reproduction
```

单图回放示例

```python
import json
from pathlib import Path
import numpy as np
from generate_lwd_v6 import replay_sample

root = Path("datasets/lwd_v6")
c = json.loads((root / "manifest.json").read_text())["config"]
with (root / "train/metadata.jsonl").open() as f:
    row = json.loads(next(f))
image, info = replay_sample(c, row, "train")
arr = np.load(root / "train/log10rho.npy", mmap_mode="r")
assert np.array_equal(image, arr[row["index"], 0])
```

正式生成后已对五个分组逐张回放，并执行 BS4 的 CPU 前向预检。验收记录保存在 `datasets/lwd_v6/audit_v6.json`、`reports/lwd_v6_all_replayed.json`、`reports/lwd_v6_preflight.json` 和 `reports/lwd_v6_summary.json`。试跑目录在 `reports` 下，使用独立随机流。全量数据未用于更新任何模型权重。
