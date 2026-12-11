"""验收三：复现旧版半精度写法的临界漏报事故。

同一份 24 步训练日程（平稳段 + 亚过载尖峰，第 0/8/16 步穿插起弧烈峰）：
* 新组件（动态溢出缩放 + 主梯度缓冲）三轮起弧溢出全部降倍重算成功，
  训练持续推进，过载电极分值越过红线 —— 报警；
* 旧版脚本（缩放恐慌压底 + 脏梯度残留 / 缩放跌死 / 溢出照更）在首轮起弧
  即翻车：参数纹丝不动（下溢归零或脏梯度锁死）或大幅跑偏（NaN），
  濒临折断的过载电极被直接放过 —— 临界漏报。
"""

import torch
import torch.nn.functional as F

from furnace import (
    ArcRound,
    HalfAccumTrainer,
    LegacyHalfTrainer,
    build_trip_net,
    inject_arc,
    make_dataset,
    overload_score,
    split_equal,
)

LR = 0.05
RED_LINE = 0.8
STEPS = 24
# 起弧计划：第 0/8/16 步，烈度逐轮升级（幅值跨数量级，梯度必然顶破 fp16 上限）
ARCS = {
    0: ArcRound(0, micro_batch=3, amp=130.0, pos=24),
    8: ArcRound(8, micro_batch=1, amp=200.0, pos=16),
    16: ArcRound(16, micro_batch=5, amp=260.0, pos=32),
}


def _schedule():
    torch.manual_seed(0)
    x, y = make_dataset(2048, 64, seed=42, spike_every=8, spike_amp=15.0)
    mbs = split_equal(x, y, 8)
    return [
        inject_arc(mbs, ARCS[s], seed=1000 + s) if s in ARCS else mbs
        for s in range(STEPS)
    ]


def _overload_probe():
    """濒临折断的过载电极：幅值 15 的尖峰波形（真值裕度 +2.25，分值应越红线）。"""
    g = torch.Generator().manual_seed(2026)
    probe = torch.randn(64, generator=g)
    probe[8:16] = 15.0
    return probe


def _run(trainer, windows):
    for w in windows:
        trainer.step(w)
    return trainer


def test_new_component_catches_overload():
    windows = _schedule()
    tr = _run(HalfAccumTrainer(build_trip_net(), lr=LR, mode="early"), windows)
    score = overload_score(tr.shadow, _overload_probe())
    assert tr.stats.overflows >= 3, "日程中应当发生多轮起弧溢出"
    assert all(torch.isfinite(p).all().item() for p in tr.master_params)
    assert score >= RED_LINE, f"新组件应当报警（分值 {score:.4f} 应 >= {RED_LINE}）"


def test_legacy_dirty_grads_and_stuck_scale_miss():
    """旧版：脏梯度残留 + 缩放恐慌压底 -> 首轮起弧即翻车 -> 纹丝不动 -> 漏报。"""
    windows = _schedule()
    lg = LegacyHalfTrainer(
        build_trip_net(), lr=LR, init_scale=2.0**16, dirty=True, panic_clamp=True
    )
    frozen_at = [p.detach().clone() for p in lg.parameters()]  # 构造后即定格
    _run(lg, windows)

    assert lg.overflows >= STEPS - 1, "首轮起弧后脏梯度应让每个窗口都翻车"
    for p, f in zip(lg.parameters(), frozen_at):
        assert torch.equal(p, f), "旧版十几步跑完参数应当纹丝不动"
    assert lg.scale == lg.min_scale, "缩放倍数应已跌死在下限"

    # 平稳窗梯度在半精度里全数下溢归零
    lg.model.zero_grad(set_to_none=True)
    x0, y0 = windows[3][0]
    loss = F.mse_loss(lg.model(x0.half()).float(), y0, reduction="sum") * (lg.scale / 2048)
    loss.backward()
    assert all(
        (p.grad == 0).all().item() for p in lg.model.parameters()
    ), "跌死后平稳窗梯度应在半精度里全数归零"

    score = overload_score(lg.model, _overload_probe())
    assert score < RED_LINE, f"旧版应当漏报（分值 {score:.4f} 应 < {RED_LINE}）"


def test_legacy_zero_each_window_still_misses():
    """旧版另一写法：每窗清零但缩放照样跌死 -> 微弱梯度下溢 -> 漏报。"""
    windows = _schedule()
    lg = LegacyHalfTrainer(
        build_trip_net(), lr=LR, init_scale=2.0**16, dirty=False, panic_clamp=True
    )
    frozen_at = [p.detach().clone() for p in lg.parameters()]
    _run(lg, windows)
    assert lg.scale == lg.min_scale
    for p, f in zip(lg.parameters(), frozen_at):
        assert torch.equal(p, f), "梯度全数下溢归零，参数应当纹丝不动"
    score = overload_score(lg.model, _overload_probe())
    assert score < RED_LINE, f"旧版应当漏报（分值 {score:.4f} 应 < {RED_LINE}）"


def test_legacy_step_anyway_blows_up():
    """最老写法：溢出照更不误 -> inf 灌进参数 -> 大幅跑偏。"""
    windows = _schedule()
    lg = _run(
        LegacyHalfTrainer(
            build_trip_net(), lr=LR, init_scale=2.0**16, skip_on_overflow=False
        ),
        windows,
    )
    assert any(
        not torch.isfinite(p).all().item() for p in lg.parameters()
    ), "溢出照更应当把参数灌成 NaN/inf（大幅跑偏）"


def test_miss_is_critical_incident():
    """对照总结：同一过载电极，新组件报警、旧版漏报 —— 临界漏报事故复现。"""
    windows = _schedule()
    new_tr = _run(HalfAccumTrainer(build_trip_net(), lr=LR, mode="early"), windows)
    legacy = _run(
        LegacyHalfTrainer(
            build_trip_net(), lr=LR, init_scale=2.0**16, dirty=True, panic_clamp=True
        ),
        windows,
    )
    probe = _overload_probe()
    new_score = overload_score(new_tr.shadow, probe)
    legacy_score = overload_score(legacy.model, probe)
    assert new_score >= RED_LINE > legacy_score
    print(
        f"\n临界漏报复现：新组件分值 {new_score:.4f}（报警） "
        f"vs 旧版分值 {legacy_score:.4f}（漏报，红线 {RED_LINE}）"
    )
