"""验收四：电炉配电调度台五种工况裁定 + 老单禁止修改。

工况：
1. 过载走高 —— 上游过载分越过红线，指令由准予通电冶炼切为强制降载断电；
2. 旧版本回读 —— 回挂冻结的老版本快照，分值低迷，维持放行；
3. 电闸锁闭 —— 过载分安全但主变电闸闭锁，本炉暂缓送电；
4. 配额耗尽 —— 过载分安全但峰谷需量配额用干，本炉暂缓送电；
5. 邻炉照常 —— 未锁且配额充裕的邻炉正常起弧。

另：已入库单据凭单号查档须原封不动，任何修改企图一律驳回。
"""

import dataclasses

import pytest
import torch

from dispatch import (
    Command,
    DispatchConsole,
    ModelRegistry,
    OrderImmutableError,
    OrderStore,
    RegistryError,
)
from furnace import (
    ArcRound,
    HalfAccumTrainer,
    LegacyHalfTrainer,
    build_trip_net,
    inject_arc,
    make_dataset,
    split_equal,
)

RED_LINE = 0.8
V_NEW = "v2.4.0-dynamic"
V_OLD = "v1.0.0-legacy-frozen"


def _train_models():
    """同一份 24 步日程训练新组件与旧版脚本，导出两个模型版本。"""
    torch.manual_seed(0)
    x, y = make_dataset(2048, 64, seed=42, spike_every=8, spike_amp=15.0)
    mbs = split_equal(x, y, 8)
    arcs = {
        0: ArcRound(0, micro_batch=3, amp=130.0, pos=24),
        8: ArcRound(8, micro_batch=1, amp=200.0, pos=16),
        16: ArcRound(16, micro_batch=5, amp=260.0, pos=32),
    }
    new_tr = HalfAccumTrainer(build_trip_net(), lr=0.05, mode="early")
    legacy = LegacyHalfTrainer(
        build_trip_net(), lr=0.05, init_scale=2.0**16, dirty=True, panic_clamp=True
    )
    for s in range(24):
        w = inject_arc(mbs, arcs[s], seed=1000 + s) if s in arcs else mbs
        new_tr.step(w)
        legacy.step(w)
    return new_tr.export_model(), legacy.model


def _calm_waveform(seed):
    """平稳运行波形：无尖峰区能量，过载分应处于安全区间。"""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(64, generator=g)
    w[8:16] = 0.0
    return w


def _arc_waveform(seed=202):
    """起弧前兆波形：幅值 15 尖峰，新模型应给出越过红线的过载分。"""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(64, generator=g)
    w[8:16] = 15.0
    return w


@pytest.fixture(scope="module")
def console():
    new_model, legacy_model = _train_models()
    registry = ModelRegistry()
    registry.register(V_NEW, new_model, frozen=True)          # 现行发布快照
    registry.register(V_OLD, legacy_model, frozen=True)       # 回挂的冻结老版本
    store = OrderStore()
    con = DispatchConsole(registry, store, red_line=RED_LINE)
    # 各工况独立电炉，互不干扰
    con.set_grid("EF-01", breaker_locked=False, quota_balance=100.0, required_demand=10.0)
    con.set_grid("EF-02", breaker_locked=False, quota_balance=100.0, required_demand=10.0)
    con.set_grid("EF-03", breaker_locked=True, quota_balance=100.0, required_demand=10.0)
    con.set_grid("EF-04", breaker_locked=False, quota_balance=25.0, required_demand=10.0)
    con.set_grid("EF-05", breaker_locked=False, quota_balance=100.0, required_demand=10.0)
    return con


def test_case1_overload_rises_switches_to_forced_cut(console):
    calm = console.issue("EF-01", V_NEW, _calm_waveform(seed=101))
    assert calm.command is Command.POWER_ON and calm.overload_score < RED_LINE
    arc = console.issue("EF-01", V_NEW, _arc_waveform())
    assert arc.overload_score >= RED_LINE, "上游过载分应越过红线"
    assert arc.command is Command.FORCED_CUT, "指令应由准予通电冶炼切为强制降载断电"


def test_case2_frozen_legacy_snapshot_still_allows(console):
    arc = console.issue("EF-02", V_OLD, _arc_waveform())
    assert arc.overload_score < RED_LINE, "冻结老版本（漏报模型）分值应低于红线"
    assert arc.command is Command.POWER_ON, "回挂冻结老版本快照应维持放行"


def test_case3_breaker_locked_holds(console):
    order = console.issue("EF-03", V_NEW, _calm_waveform(seed=103))
    assert order.overload_score < RED_LINE, "过载分处于安全区间"
    assert order.command is Command.HOLD, "主变电闸锁死应暂缓送电"


def test_case4_quota_exhausted_holds(console):
    # EF-04 配额 25，单次需量 10：前两单放行，第三单配额用干暂缓
    o1 = console.issue("EF-04", V_NEW, _calm_waveform(seed=104))
    o2 = console.issue("EF-04", V_NEW, _calm_waveform(seed=105))
    assert o1.command is Command.POWER_ON and o2.command is Command.POWER_ON
    assert console.grid["EF-04"].quota_balance < console.grid["EF-04"].required_demand
    o3 = console.issue("EF-04", V_NEW, _calm_waveform(seed=106))
    assert o3.overload_score < RED_LINE
    assert o3.command is Command.HOLD, "需量配额用干应暂缓送电"


def test_case5_neighbor_furnace_unaffected(console):
    order = console.issue("EF-05", V_NEW, _calm_waveform(seed=107))
    assert order.overload_score < RED_LINE
    assert order.command is Command.POWER_ON, "未锁且配额充裕的邻炉应正常起弧"


def test_frozen_version_cannot_be_overwritten(console):
    with pytest.raises(RegistryError):
        console.registry.register(V_OLD, build_trip_net(), frozen=True)


def test_stored_orders_are_frozen_and_immutable(console):
    arc = console.issue("EF-01", V_NEW, _arc_waveform(seed=203))
    no = arc.order_no
    score0, cmd0 = arc.overload_score, arc.command

    # 改单企图：库层驳回
    with pytest.raises(OrderImmutableError):
        console.store.amend(no, command=Command.POWER_ON)
    # 单据本体：frozen dataclass，字段写不进去
    with pytest.raises(dataclasses.FrozenInstanceError):
        arc.command = Command.POWER_ON

    # 时过境迁：电炉状态翻转、再签新单，老单查档仍须原封不动
    console.set_grid("EF-01", breaker_locked=True, quota_balance=0.0)
    console.issue("EF-01", V_NEW, _calm_waveform(seed=108))
    archived = console.store.get(no)
    assert archived.overload_score == score0 and archived.command is cmd0
    assert archived.model_version == V_NEW
