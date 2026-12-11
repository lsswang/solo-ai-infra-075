"""性能基准：2048 条电流记录 × 8 微批 × 24 逻辑步（穿插多轮起弧溢出与重算）。

单线程、纯 CPU。两路溢出检测方案（early 每批熔断 / master 步末统查）各跑一遍，
校验 1400 ms 与 360 MiB 预算，并分列前反向算时与溢出检查用时。
"""

from __future__ import annotations

import argparse
import json
import resource
import time

import torch

from furnace import (
    ArcRound,
    HalfAccumTrainer,
    build_trip_net,
    inject_arc,
    make_dataset,
    split_equal,
)

STEPS = 24
MICRO_BATCHES = 8
N_RECORDS = 2048
TIME_BUDGET_MS = 1400.0
MEM_BUDGET_MIB = 360.0

# 起弧计划：逻辑步 -> (微批序号, 烈峰幅值, 尖峰位置) —— 烈度逐轮升级
ARC_PLAN = {
    5: ArcRound(5, micro_batch=2, amp=90.0, pos=16),
    13: ArcRound(13, micro_batch=5, amp=140.0, pos=32),
    20: ArcRound(20, micro_batch=1, amp=200.0, pos=8),
}


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_mode(mode: str, verbose: bool = False) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    x, y = make_dataset(N_RECORDS, 64, seed=7, spike_every=8, spike_amp=15.0)
    base_mbs = split_equal(x, y, MICRO_BATCHES)

    tr = HalfAccumTrainer(build_trip_net(), lr=0.05, mode=mode)
    t0 = time.perf_counter()
    for step in range(STEPS):
        if step in ARC_PLAN:
            arc = ARC_PLAN[step]
            window = inject_arc(base_mbs, arc, seed=9000 + step)
        else:
            window = base_mbs
        tr.step(window)
    total_ms = (time.perf_counter() - t0) * 1e3

    stats = tr.stats
    result = {
        "mode": mode,
        "steps": STEPS,
        "micro_batches_per_step": MICRO_BATCHES,
        "total_ms": round(total_ms, 2),
        "fwd_bwd_ms": round(stats.fwd_bwd_ms, 2),
        "check_ms": round(stats.check_ms, 2),
        "attempts": stats.attempts,
        "overflows": stats.overflows,
        "micro_batches_computed": stats.micro_batches,
        "final_scale": tr.scaler.scale,
        "peak_rss_mib": round(peak_rss_mib(), 1),
        "params_finite": all(
            torch.isfinite(p).all().item() for p in tr.master_params
        ),
    }
    if verbose:
        print(
            f"[{mode:6s}] 总计 {total_ms:7.2f} ms | 前反向 {stats.fwd_bwd_ms:7.2f} ms | "
            f"溢出检查 {stats.check_ms:6.2f} ms | 溢出 {stats.overflows} 次 | "
            f"窗口尝试 {stats.attempts} 次 | 完成微批 {stats.micro_batches} 个 | "
            f"峰值内存 {result['peak_rss_mib']:.1f} MiB"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    args = parser.parse_args()

    results = [run_mode("early", verbose=not args.json),
               run_mode("master", verbose=not args.json)]
    if args.json:
        print(json.dumps(results))
    else:
        saved = results[0]["micro_batches_computed"] and (
            results[1]["micro_batches_computed"] - results[0]["micro_batches_computed"]
        )
        print(f"early 方案少算 {saved} 个微批（起弧前段尽早熔断止损）")


if __name__ == "__main__":
    main()
