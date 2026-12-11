"""配电指令单据库：单据一经签发即定格，禁止修改，凭单号查档。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Command(Enum):
    POWER_ON = "准予通电冶炼"
    FORCED_CUT = "强制降载断电"
    HOLD = "暂缓送电"


@dataclass(frozen=True)
class DispatchOrder:
    """配电指令单据。frozen=True：开单当刻的过载分与指令原封不动定格。"""

    order_no: str
    furnace_id: str
    model_version: str
    overload_score: float
    command: Command
    issued_at: str


class OrderStoreError(RuntimeError):
    pass


class OrderImmutableError(OrderStoreError):
    pass


class OrderNotFoundError(OrderStoreError):
    pass


class OrderStore:
    def __init__(self) -> None:
        self._orders: dict[str, DispatchOrder] = {}

    def put(self, order: DispatchOrder) -> None:
        if order.order_no in self._orders:
            raise OrderStoreError(f"单号重复: {order.order_no}")
        self._orders[order.order_no] = order

    def get(self, order_no: str) -> DispatchOrder:
        """凭单号查档：返回开单当刻定格的原件（不可变对象）。"""
        try:
            return self._orders[order_no]
        except KeyError:
            raise OrderNotFoundError(f"查无此单: {order_no}") from None

    def amend(self, order_no: str, **changes) -> None:
        """老单禁止修改 —— 任何改写企图一律拒绝。"""
        raise OrderImmutableError(
            f"配电指令单据 {order_no} 一经签发禁止修改（驳回字段: {sorted(changes)}）"
        )

    def __len__(self) -> int:
        return len(self._orders)
