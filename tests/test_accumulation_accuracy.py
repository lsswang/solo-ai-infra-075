"""验收一：各类微批切分严密贴合高精度单步基线。

整批直跑、均等切块、大小参差切分，解缩放后的梯度与参数更新
都必须紧贴 fp32 整批单步基线；多步连跑轨迹同样不得漂移。
"""

import torch

from furnace import FP32Baseline, HalfAccumTrainer, build_trip_net, make_dataset
from furnace import split_equal, split_sizes

LR = 0.05
MOMENTUM = 0.9
GRAD_TOL = 1e-3    # 实测约 1.4e-4
PARAM_TOL = 1e-4   # 实测约 3.4e-6


def _flat(tensors):
    return torch.cat([t.flatten() for t in tensors])


def _rel_err(a, b):
    return ((_flat(a) - _flat(b)).norm() / _flat(b).norm()).item()


def _clean_dataset():
    # 纯平稳数据（不起弧）：验证常态回合的贴合度
    return make_dataset(2048, 64, seed=42, spike_every=10**9)


SPLITS = {
    "整批直跑": lambda x, y: [(x, y)],
    "均等切块8": lambda x, y: split_equal(x, y, 8),
    "参差切分A": lambda x, y: split_sizes(x, y, [1024, 512, 256, 128, 64, 32, 24, 8]),
    "参差切分B": lambda x, y: split_sizes(x, y, [1500, 400, 100, 48]),
}


def test_split_fidelity_vs_fp32_baseline():
    x, y = _clean_dataset()
    for name, splitter in SPLITS.items():
        for mode in ("early", "master"):
            model = build_trip_net()
            base = FP32Baseline(model, lr=LR, momentum=MOMENTUM)
            base.step(x, y)

            tr = HalfAccumTrainer(model, lr=LR, momentum=MOMENTUM, mode=mode)
            rec = tr.step(splitter(x, y))

            assert rec.ok and rec.attempts == 1, f"{name}/{mode}: 平稳步不应溢出"
            g_rel = _rel_err(tr.master_grads, base.grads())
            p_rel = _rel_err(tr.master_params, base.parameters())
            assert g_rel < GRAD_TOL, f"{name}/{mode}: 梯度偏差 {g_rel:.2e} 超差"
            assert p_rel < PARAM_TOL, f"{name}/{mode}: 参数偏差 {p_rel:.2e} 超差"


def test_multi_step_trajectory_no_drift():
    """多步累积：连跑 6 步，每步都与 fp32 基线对齐，轨迹不得漂移。"""
    x, y = _clean_dataset()
    model = build_trip_net()
    base = FP32Baseline(model, lr=LR, momentum=MOMENTUM)
    tr = HalfAccumTrainer(model, lr=LR, momentum=MOMENTUM, mode="early")
    mbs = split_equal(x, y, 8)
    for step in range(6):
        tr.step(mbs)
        base.step(x, y)
        p_rel = _rel_err(tr.master_params, base.parameters())
        assert p_rel < PARAM_TOL, f"第 {step} 步参数漂移 {p_rel:.2e} 超差"


def test_uneven_split_equals_full_batch_gradient():
    """参差切分与整批直跑的解缩放梯度应互相一致（都在 fp16 误差内）。"""
    x, y = _clean_dataset()
    model = build_trip_net()
    tr_full = HalfAccumTrainer(model, lr=LR, mode="early")
    tr_full.step([(x, y)])
    tr_uneven = HalfAccumTrainer(model, lr=LR, mode="early")
    tr_uneven.step(split_sizes(x, y, [777, 513, 256, 256, 128, 64, 30, 24]))
    g_rel = _rel_err(tr_full.master_grads, tr_uneven.master_grads)
    assert g_rel < GRAD_TOL, f"参差切分与整批梯度偏差 {g_rel:.2e} 超差"
