"""验收二：电弧溢出回退零污染，降倍重试成功。

窗口内任一微批冒出 inf/nan，当步逻辑更新整步作废：
主参数、优化器内部状态与步前逐位一致，半截梯度全部清空；
随后缩放器降倍重算，重试成功后的参数更新紧贴 fp32 基线。
"""

import io

import torch

from furnace import (
    ArcRound,
    FP32Baseline,
    HalfAccumTrainer,
    build_trip_net,
    inject_arc,
    make_dataset,
    split_equal,
)

LR = 0.05
MOMENTUM = 0.9


def _state_bytes(state_dict):
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return buf.getvalue()


def _flat(tensors):
    return torch.cat([t.flatten() for t in tensors])


def _setup():
    torch.manual_seed(0)
    model = build_trip_net()
    x, y = make_dataset(2048, 64, seed=42, spike_every=10**9)
    mbs = split_equal(x, y, 8)
    return model, x, y, mbs


def test_overflow_abort_zero_pollution():
    model, x, y, mbs = _setup()
    tr = HalfAccumTrainer(model, lr=LR, momentum=MOMENTUM, mode="early")
    # 先跑两个平稳步，让优化器攒下动量等内部状态
    tr.step(mbs)
    tr.step(mbs)

    snap_params, snap_opt = tr.snapshot()
    snap_scale = tr.scaler.scale

    # 起弧窗口：第 2 号微批注入烈峰，必然顶破 fp16 上限
    arc_mbs = inject_arc(mbs, ArcRound(step=2, micro_batch=2, amp=130.0, pos=24), seed=555)
    ok = tr.attempt(arc_mbs)
    assert not ok, "起弧窗口应当触发溢出作废"

    # 零污染：主参数逐位一致
    for p, s in zip(tr.master_params, snap_params):
        assert torch.equal(p, s), "溢出作废后主参数被污染"
    # 优化器内部状态逐位一致（动量缓冲等）
    assert _state_bytes(tr.optimizer.state_dict()) == _state_bytes(snap_opt), (
        "溢出作废后优化器状态被污染"
    )
    # 半截梯度全部清空，不许残留半点脏数据
    assert all((g == 0).all().item() for g in tr.master_grads), "主梯度缓冲残留脏数据"
    assert all(p.grad is None for p in tr.shadow.parameters()), "影子梯度残留脏数据"
    # attempt 本身不动缩放倍数（降倍由调度层执行）
    assert tr.scaler.scale == snap_scale


def test_retry_after_backoff_matches_baseline():
    model, x, y, mbs = _setup()
    tr = HalfAccumTrainer(model, lr=LR, momentum=MOMENTUM, mode="early")
    tr.step(mbs)
    tr.step(mbs)

    arc_mbs = inject_arc(mbs, ArcRound(step=2, micro_batch=2, amp=130.0, pos=24), seed=555)
    scale_before = tr.scaler.scale
    rec = tr.step(arc_mbs)  # 内部自动：溢出 -> 降倍 -> 重算

    assert rec.attempts >= 2, "应当经历了降倍重算"
    assert tr.scaler.scale < scale_before, "溢出后缩放倍数应当下调"
    assert rec.aborted_at and all(i == 2 for i in rec.aborted_at), (
        "early 模式应在起弧微批处尽早熔断"
    )

    # fp32 基线：同初始模型、同日程、同起弧窗口
    base = FP32Baseline(model, lr=LR, momentum=MOMENTUM)
    base.step(x, y)
    base.step(x, y)
    base.step(torch.cat([b[0] for b in arc_mbs]), torch.cat([b[1] for b in arc_mbs]))
    p_rel = (
        (_flat(tr.master_params) - _flat(base.parameters())).norm()
        / _flat(base.parameters()).norm()
    ).item()
    assert p_rel < 2e-3, f"降倍重试后的参数更新偏离基线 {p_rel:.2e}"


def test_master_mode_checks_at_window_end():
    """master 方案攒满全窗才查验：熔断位置应在窗口末尾，且回退同样零污染。"""
    model, x, y, mbs = _setup()
    tr = HalfAccumTrainer(model, lr=LR, momentum=MOMENTUM, mode="master")
    tr.step(mbs)
    tr.step(mbs)
    snap_params, snap_opt = tr.snapshot()

    arc_mbs = inject_arc(mbs, ArcRound(step=2, micro_batch=2, amp=130.0, pos=24), seed=555)
    rec = tr.step(arc_mbs)
    assert rec.attempts >= 2
    assert rec.aborted_at and all(i == 7 for i in rec.aborted_at), (
        "master 模式应攒满全窗后在末尾查验"
    )
    # 重试成功，终态参数有限
    assert all(torch.isfinite(p).all().item() for p in tr.master_params)

    # 另起一个只做单次 attempt 的对照：确认 master 模式回退也是零污染
    tr2 = HalfAccumTrainer(model, lr=LR, momentum=MOMENTUM, mode="master")
    tr2.step(mbs)
    snap2_params, snap2_opt = tr2.snapshot()
    assert not tr2.attempt(arc_mbs)
    for p, s in zip(tr2.master_params, snap2_params):
        assert torch.equal(p, s)
    assert _state_bytes(tr2.optimizer.state_dict()) == _state_bytes(snap2_opt)
    assert all((g == 0).all().item() for g in tr2.master_grads)


def test_scale_recovers_after_arc():
    """起弧过后缩放倍数应当随连胜回升，不会跌死在低位。"""
    model, x, y, mbs = _setup()
    tr = HalfAccumTrainer(model, lr=LR, momentum=MOMENTUM, mode="early")
    tr.step(mbs)
    arc_mbs = inject_arc(mbs, ArcRound(step=1, micro_batch=3, amp=130.0, pos=24), seed=777)
    tr.step(arc_mbs)
    low = tr.scaler.scale
    for _ in range(4):
        tr.step(mbs)
    assert tr.scaler.scale > low, "缩放倍数应当随连胜回升"
