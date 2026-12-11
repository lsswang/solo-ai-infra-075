"""旧版半精度训练脚本 —— 用于复现临界漏报事故。

两类历史缺陷都保留，供对照验收：

1. ``dirty=True``：窗口中途撞见 inf/nan 时只跳过更新、草草退回，
   已攒下的半截梯度（含 inf）残留在 fp16 ``param.grad`` 里不清零，
   后续每个窗口都叠在脏数据上，永远翻不了身；
2. 缩放倍数只降不升且下限极低（2^-24）：几轮起弧溢出后倍数跌死在低位，
   平稳段微弱梯度乘上倍数后在半精度里全数下溢归零，
   十几步跑完参数纹丝不动 —— 濒临折断的过载电极被直接放过（漏报）。

另有 ``skip_on_overflow=False`` 的最老写法：溢出照更不误，
inf 直接灌进参数，十几步后参数大幅跑偏（NaN）。
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F


class LegacyHalfTrainer:
    def __init__(self, model, lr: float = 0.05, momentum: float = 0.9,
                 init_scale: float = 2.0**13, min_scale: float = 2.0**-24,
                 dirty: bool = True, skip_on_overflow: bool = True,
                 panic_clamp: bool = True) -> None:
        self.model = copy.deepcopy(model).half()  # 参数直接就是 fp16，没有主参数
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=momentum)
        self.scale = float(init_scale)
        self.min_scale = float(min_scale)
        self.dirty = dirty
        self.skip_on_overflow = skip_on_overflow
        self.panic_clamp = panic_clamp
        self.overflows = 0

    def step(self, micro_batches) -> bool:
        n_total = sum(len(x) for x, _ in micro_batches)
        if not self.dirty:
            self.model.zero_grad(set_to_none=True)
        for x, y in micro_batches:
            out = self.model(x.half())
            loss = F.mse_loss(out.float(), y, reduction="sum") * (self.scale / n_total)
            loss.backward()  # 梯度直接攒在 fp16 param.grad 上

        params = list(self.model.parameters())
        finite = all(
            p.grad is not None and torch.isfinite(p.grad).all().item() for p in params
        )
        if not finite:
            self.overflows += 1
            # 缺陷一：倍数只降不升；旧脚本一撞溢出就直接压到地板，从此跌死
            self.scale = self.min_scale if self.panic_clamp else max(
                self.min_scale, self.scale * 0.5
            )
            if self.skip_on_overflow:
                # 缺陷二：不清零已攒下的半截脏梯度便草草退回
                return False
            # 最老写法：溢出照更不误，inf 直接灌进参数
        with torch.no_grad():
            for p in params:
                p.grad.div_(self.scale)  # 半精度下微弱梯度在此下溢归零
        self.optimizer.step()
        return finite

    def parameters(self):
        return list(self.model.parameters())
