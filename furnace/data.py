"""合成电极电流波形数据与微批切分工具。

* 平稳段：波形 ~ N(0, 1)，过载裕度由前 4 个采样点的线性组合加偏置给出（可学习）；
* 亚过载尖峰（幅值 8~30）：裕度随幅值线性抬升，供模型学习“尖峰 -> 危险”；
* 起弧烈峰（幅值 >= 60，幅值跨越数个数量级中的高位段）：前向在半精度下仍有限，
  但反向梯度幅值比平稳段高约两个数量级，乘上缩放倍数即顶破 fp16 上限 ——
  用来确定性地触发“起弧溢出 -> 降倍重算”。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

SPIKE_SLICE = slice(8, 16)  # 尖峰注入的采样点区间


def make_dataset(n: int = 2048, dim: int = 64, seed: int = 1234,
                 spike_every: int = 8, spike_amp: float = 15.0):
    """生成 2048 条电流记录：大部分平稳，每隔 spike_every 条夹一个亚过载尖峰。

    返回 (X, Y)：X 为 fp32 波形，Y 为 fp32 过载裕度目标。
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dim, generator=g)
    y = -1.0 + 0.1 * x[:, :4].sum(dim=1, keepdim=True)
    for i in range(0, n, spike_every):
        x[i, SPIKE_SLICE] = spike_amp
        y[i] = 0.15 * spike_amp
    return x, y


def make_arc_batch(n: int, dim: int = 64, amp: float = 60.0,
                   pos: int = 24, seed: int = 999):
    """构造一个含起弧烈峰的微批：梯度幅值远超平稳段，用于触发溢出。"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, dim, generator=g)
    x[:, pos:pos + 8] = amp
    y = torch.full((n, 1), 0.15 * amp)
    return x, y


def split_equal(x: torch.Tensor, y: torch.Tensor, k: int):
    """均等切块：整批切成 k 个微批。"""
    assert len(x) % k == 0, "样本数须被微批数整除"
    size = len(x) // k
    return [(x[i * size:(i + 1) * size], y[i * size:(i + 1) * size]) for i in range(k)]


def split_sizes(x: torch.Tensor, y: torch.Tensor, sizes):
    """大小参差的切分：按给定各微批样本数切分。"""
    assert sum(sizes) == len(x), "各微批样本数之和须等于整批样本数"
    out, off = [], 0
    for s in sizes:
        out.append((x[off:off + s], y[off:off + s]))
        off += s
    return out


@dataclass
class ArcRound:
    """一轮起弧计划：在指定逻辑步，把指定序号的微批替换为烈峰批次。"""
    step: int
    micro_batch: int
    amp: float
    pos: int = 24


def inject_arc(micro_batches, arc: ArcRound, seed: int):
    """把窗口中指定微批替换为起弧批次（返回新列表，不改原数据）。"""
    x_arc, y_arc = make_arc_batch(len(micro_batches[arc.micro_batch][0]),
                                  dim=micro_batches[arc.micro_batch][0].shape[1],
                                  amp=arc.amp, pos=arc.pos, seed=seed)
    out = list(micro_batches)
    out[arc.micro_batch] = (x_arc, y_arc)
    return out
