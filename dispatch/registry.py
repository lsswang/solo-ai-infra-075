"""模型版本注册处：按版本号拉取电极过载分值。

* 冻结快照（frozen=True）：注册即深拷贝定格，之后无论模型怎么继续训练、
  无论是否重复注册同名版本，快照分值都保持注册当刻的读数 ——
  对应“回挂冻结的老版本快照则维持放行”；
* 现行版本（frozen=False）：持有模型引用，随训练推进分值自然更新。
"""

from __future__ import annotations

import copy

import torch

from furnace.model import overload_score


class RegistryError(RuntimeError):
    pass


class ModelRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, dict] = {}

    def register(self, version: str, model, *, frozen: bool = False) -> None:
        if version in self._entries and self._entries[version]["frozen"]:
            raise RegistryError(f"版本 {version} 已冻结，禁止覆盖注册")
        self._entries[version] = {
            "model": copy.deepcopy(model) if frozen else model,
            "frozen": frozen,
        }

    def is_frozen(self, version: str) -> bool:
        return self._entries[version]["frozen"]

    def score(self, version: str, features: torch.Tensor) -> float:
        """按版本号拉取某条电流波形的电极过载分值。"""
        try:
            entry = self._entries[version]
        except KeyError:
            raise RegistryError(f"未注册的模型版本: {version}") from None
        return overload_score(entry["model"], features)
