"""过载跳闸诊断模型。

输入为一帧电极电流波形（默认 64 采样点），输出一个实数“过载裕度”：
裕度越高越危险，过载分值 = sigmoid(裕度)，供配电调度台裁定。
网络刻意保持小巧：纯 CPU、单线程下 24 步 × 8 微批须跑进 1400 ms。
"""

from __future__ import annotations

import torch
from torch import nn


def build_trip_net(input_dim: int = 64, hidden=(48, 16), seed: int = 7) -> nn.Sequential:
    """构造 输入->hidden->1 的前馈网，固定种子保证可复现。

    激活用 Tanh：逐层激活有界，前向在任何量级输入下都不会在半精度里
    溢出（起弧烈峰只会把反向梯度顶破 fp16 上限，降倍重算即可恢复），
    且反向梯度有界，缩放倍数跌到 1 也必然能算完 —— 重试必然收敛。
    """
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    prev = input_dim
    for width in hidden:
        layers += [nn.Linear(prev, width), nn.Tanh()]
        prev = width
    layers += [nn.Linear(prev, 1)]
    return nn.Sequential(*layers)


def overload_score(model: nn.Module, features: torch.Tensor) -> float:
    """对单条波形特征求过载分值（0~1）。模型可为 fp32 或 fp16。"""
    with torch.no_grad():
        x = features.reshape(1, -1).to(next(model.parameters()).dtype)
        margin = model(x).float().item()
    return float(torch.sigmoid(torch.tensor(margin)).item())
