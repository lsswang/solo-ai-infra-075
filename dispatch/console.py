"""电炉配电调度台。

裁定链路：按模型版本号拉取电极过载分值，再结合主变电闸闭锁标记与
峰谷需量配额余额签发通电令：

* 过载分 >= 红线            -> 强制降载断电（即便此前准予通电也立即切换）；
* 过载分安全，但电闸闭锁    -> 暂缓送电；
* 过载分安全，但配额余额不足 -> 暂缓送电；
* 其余                      -> 准予通电冶炼，并扣减当次需量配额。

每签一单即入库定格，事后凭单号查档，读到的仍是开单当刻的过载分与指令。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from datetime import datetime, timezone

import torch

from .registry import ModelRegistry
from .store import Command, DispatchOrder, OrderStore


@dataclass
class FurnaceGridState:
    """单座电炉的配电侧状态。"""

    breaker_locked: bool = False      # 主变电闸闭锁标记
    quota_balance: float = 100.0      # 峰谷需量配额余额
    required_demand: float = 10.0     # 本炉起弧一次所需需量


class DispatchConsole:
    def __init__(self, registry: ModelRegistry, store: OrderStore,
                 red_line: float = 0.8) -> None:
        self.registry = registry
        self.store = store
        self.red_line = red_line
        self.grid: dict[str, FurnaceGridState] = {}
        self._seq = itertools.count(1)

    def set_grid(self, furnace_id: str, **kwargs) -> FurnaceGridState:
        state = self.grid.setdefault(furnace_id, FurnaceGridState())
        for key, value in kwargs.items():
            setattr(state, key, value)
        return state

    def issue(self, furnace_id: str, model_version: str,
              features: torch.Tensor) -> DispatchOrder:
        """连环查验一座电炉并签发通电令（单据随即入库定格）。"""
        score = self.registry.score(model_version, features)
        state = self.grid.setdefault(furnace_id, FurnaceGridState())

        if score >= self.red_line:
            command = Command.FORCED_CUT
        elif state.breaker_locked or state.quota_balance < state.required_demand:
            command = Command.HOLD
        else:
            command = Command.POWER_ON
            state.quota_balance -= state.required_demand  # 签发即扣当次需量

        order = DispatchOrder(
            order_no=f"PD-{next(self._seq):06d}",
            furnace_id=furnace_id,
            model_version=model_version,
            overload_score=score,
            command=command,
            issued_at=datetime.now(timezone.utc).isoformat(),
        )
        self.store.put(order)
        return order
