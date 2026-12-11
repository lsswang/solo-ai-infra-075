"""动态溢出缩放 + 多步微批累积训练器（纯 CPU、半精度前反向）。

设计要点
--------
* 计算在 fp16 影子模型上进行；参数真值保存在 fp32 主参数中，优化器只更新主参数，
  步末再把主参数重新映射回影子模型 —— 半精度误差不会随步数在主参数上累积。
* 每个逻辑步开辟一份 fp32 主梯度缓冲，攒满整个累积窗口后统一解缩放，
  再交给优化器。参数与优化器状态只有在确认全窗梯度有限之后才会被触碰，
  因此溢出作废时天然“零污染”：主参数、优化器内部状态与步前分毫不差。
* 有限性检查两路方案：
    - ``mode='master'``：攒满全窗，步末统一查验。每批零检查开销，
      代价是溢出时后半段微批白算；
    - ``mode='early'`` ：每个微批反传完立刻扫一遍，发现 inf/nan 立即熔断回退，
      起弧前段一飙峰就止损，常态回合则多付每批扫描开销。
* 任一微批冒出 inf/nan -> 当步逻辑更新整步作废：清空主梯度缓冲与影子梯度，
  缩放器降倍，随后用同一窗口数据重算（数据与参数均未变，重算确定性一致）。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .scaler import DynamicOverflowScaler


@dataclass
class TrainerStats:
    """分项计时与事件计数（毫秒）。"""

    fwd_bwd_ms: float = 0.0   # 前向 + 反向纯算时
    check_ms: float = 0.0     # 溢出检查用时
    windows: int = 0          # 逻辑步数
    attempts: int = 0         # 窗口尝试次数（含重算）
    overflows: int = 0        # 溢出次数
    micro_batches: int = 0    # 实际完成的微批反传数（熔断时少于窗口全长）


@dataclass
class StepRecord:
    """一个逻辑步的留痕：缩放倍数轨迹、各次尝试的熔断位置。"""

    step: int
    scale_before: float
    scale_after: float
    attempts: int
    aborted_at: list = field(default_factory=list)  # 各次尝试熔断的微批序号
    ok: bool = True


class HalfAccumTrainer:
    def __init__(self, model, lr: float = 0.05, momentum: float = 0.9,
                 mode: str = "early", scaler: DynamicOverflowScaler | None = None,
                 clip_norm: float | None = 50.0, max_retries: int = 32) -> None:
        if mode not in ("early", "master"):
            raise ValueError("mode 须为 'early' 或 'master'")
        self.mode = mode
        self.scaler = scaler or DynamicOverflowScaler()
        self.clip_norm = clip_norm
        self.max_retries = max_retries

        # fp32 主参数（参数真值，优化器只作用于它）
        self.master_params = [
            p.detach().clone().float() for p in model.parameters()
        ]
        # fp16 影子模型（前反向计算载体）
        self.shadow = copy.deepcopy(model).half()
        for p in self.shadow.parameters():
            p.requires_grad_(True)
        # fp32 主梯度缓冲：攒满全窗再统一解缩查验
        self.master_grads = [torch.zeros_like(p) for p in self.master_params]

        self.optimizer = torch.optim.SGD(
            self.master_params, lr=lr, momentum=momentum
        )
        self.stats = TrainerStats()
        self.history: list[StepRecord] = []
        self._step_no = 0
        self._aborted_at: list[int] = []
        self.sync_shadow()

    # ------------------------------------------------------------------ 工具
    def sync_shadow(self) -> None:
        """把 fp32 主参数映射回 fp16 影子模型。"""
        with torch.no_grad():
            for ps, pm in zip(self.shadow.parameters(), self.master_params):
                ps.copy_(pm)

    def _zero_grads(self) -> None:
        """清空主梯度缓冲与影子梯度 —— 溢出回退时不许残留半点脏数据。"""
        for g in self.master_grads:
            g.zero_()
        self.shadow.zero_grad(set_to_none=True)

    def snapshot(self):
        """抓取主参数与优化器状态的逐位副本（验收零污染用）。"""
        params = [p.clone() for p in self.master_params]
        opt_state = copy.deepcopy(self.optimizer.state_dict())
        return params, opt_state

    def export_model(self):
        """导出携带当前主参数的 fp32 模型（供调度台注册打分）。"""
        model = copy.deepcopy(self.shadow).float()
        with torch.no_grad():
            for p, pm in zip(model.parameters(), self.master_params):
                p.copy_(pm)
        return model

    # -------------------------------------------------------------- 核心逻辑
    def attempt(self, micro_batches) -> bool:
        """按当前缩放倍数跑一遍累积窗口；成功返回 True，溢出作废返回 False。

        返回 False 时保证：主参数、优化器状态、影子参数全部与尝试前一致，
        主梯度缓冲与影子梯度已清零。
        """
        n_total = sum(len(x) for x, _ in micro_batches)
        scale = self.scaler.scale
        self.stats.attempts += 1
        self._zero_grads()

        shadow_params = list(self.shadow.parameters())
        for mb_idx, (x, y) in enumerate(micro_batches):
            self.shadow.zero_grad(set_to_none=True)  # 每批独立反传，主缓冲负责跨批累加
            t0 = time.perf_counter()
            out = self.shadow(x.half())
            # sum 归一化 / n_total：等价于整批 mean 损失，天然支持大小参差微批
            loss = F.mse_loss(out.float(), y, reduction="sum") * (scale / n_total)
            loss.backward()
            self.stats.fwd_bwd_ms += (time.perf_counter() - t0) * 1e3
            self.stats.micro_batches += 1

            if self.mode == "early":
                # 每批反传完立刻扫一遍有限性，尽早熔断
                t0 = time.perf_counter()
                finite = all(
                    torch.isfinite(p.grad).all().item() for p in shadow_params
                )
                self.stats.check_ms += (time.perf_counter() - t0) * 1e3
                if not finite:
                    self._on_overflow(mb_idx)
                    return False

            with torch.no_grad():
                for g, p in zip(self.master_grads, shadow_params):
                    g.add_(p.grad.float())

        if self.mode == "master":
            # 攒满全窗，步末统一查验
            t0 = time.perf_counter()
            finite = all(torch.isfinite(g).all().item() for g in self.master_grads)
            self.stats.check_ms += (time.perf_counter() - t0) * 1e3
            if not finite:
                self._on_overflow(len(micro_batches) - 1)
                return False

        # 全窗梯度有限：解缩放，（可选）按范数裁剪，再落到主参数上
        with torch.no_grad():
            for g in self.master_grads:
                g.div_(scale)
            if self.clip_norm is not None:
                total = torch.sqrt(
                    sum((g ** 2).sum() for g in self.master_grads)
                ).item()
                if total > self.clip_norm:
                    factor = self.clip_norm / (total + 1e-12)
                    for g in self.master_grads:
                        g.mul_(factor)
            for p, g in zip(self.master_params, self.master_grads):
                p.grad = g.clone()
        self.optimizer.step()
        for p in self.master_params:
            p.grad = None
        self.sync_shadow()
        return True

    def _on_overflow(self, mb_idx: int) -> None:
        self.stats.overflows += 1
        self._aborted_at.append(mb_idx)
        self._zero_grads()  # 半截梯度全部清空，不留脏数据

    def step(self, micro_batches) -> StepRecord:
        """一个逻辑步：溢出则降倍重算，直到窗口成功（或重试耗尽）。"""
        scale_before = self.scaler.scale
        self._aborted_at: list[int] = []
        attempts = 0
        while True:
            attempts += 1
            if self.attempt(micro_batches):
                break
            self.scaler.on_overflow()
            if attempts > self.max_retries:
                raise RuntimeError("缩放倍数已跌至下限仍持续溢出，窗口无法完成")
        self.scaler.on_success()
        self.stats.windows += 1
        rec = StepRecord(
            step=self._step_no,
            scale_before=scale_before,
            scale_after=self.scaler.scale,
            attempts=attempts,
            aborted_at=list(self._aborted_at),
        )
        self.history.append(rec)
        self._step_no += 1
        return rec
