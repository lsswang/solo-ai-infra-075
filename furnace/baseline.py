"""高精度单步基线：fp32 整批直跑，作为梯度与参数更新的参考真值。"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F


class FP32Baseline:
    def __init__(self, model, lr: float = 0.05, momentum: float = 0.9,
                 clip_norm: float | None = 50.0) -> None:
        self.model = copy.deepcopy(model).float()
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=lr, momentum=momentum
        )
        self.clip_norm = clip_norm

    def step(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """整批一次性前反向（mean 损失），与累积窗口的归一化口径一致。"""
        self.optimizer.zero_grad()
        loss = F.mse_loss(self.model(x), y, reduction="mean")
        loss.backward()
        if self.clip_norm is not None:
            with torch.no_grad():
                total = torch.sqrt(
                    sum((p.grad ** 2).sum() for p in self.model.parameters())
                ).item()
                if total > self.clip_norm:
                    factor = self.clip_norm / (total + 1e-12)
                    for p in self.model.parameters():
                        p.grad.mul_(factor)
        self.optimizer.step()

    def parameters(self):
        return list(self.model.parameters())

    def grads(self):
        return [p.grad.clone() for p in self.model.parameters()]
