"""验收五：性能与内存预算。

2048 条电流记录 × 8 微批 × 24 逻辑步（穿插多轮起弧溢出与重算），
单线程总计 1400 ms 内收尾，峰值内存锁在 360 MiB 下，
并分列前反向算时及溢出检查用时。两路溢出检测方案各自达标。

基准在独立子进程中执行，保证计时与峰值内存不受测试进程其它用例影响。
"""

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIME_BUDGET_MS = 1400.0
MEM_BUDGET_MIB = 360.0


@pytest.fixture(scope="module")
def benchmark_results():
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "benchmark.py"), "--json"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    return {entry["mode"]: entry for entry in json.loads(proc.stdout)}


def test_time_budget(benchmark_results):
    for mode, res in benchmark_results.items():
        assert res["total_ms"] < TIME_BUDGET_MS, (
            f"{mode} 方案总耗时 {res['total_ms']} ms 超出 {TIME_BUDGET_MS} ms 预算"
        )


def test_memory_budget(benchmark_results):
    for mode, res in benchmark_results.items():
        assert res["peak_rss_mib"] < MEM_BUDGET_MIB, (
            f"{mode} 方案峰值内存 {res['peak_rss_mib']} MiB 超出 {MEM_BUDGET_MIB} MiB 预算"
        )


def test_arc_overflows_and_retries_happened(benchmark_results):
    for mode, res in benchmark_results.items():
        assert res["overflows"] >= 3, "24 步中应穿插多轮起弧溢出"
        assert res["attempts"] == 24 + res["overflows"], "每次溢出都应触发一次降倍重算"
        assert res["params_finite"], "24 步连跑后参数必须保持有限"


def test_early_mode_saves_compute(benchmark_results):
    """early 方案在起弧前段尽早熔断，完成的微批数应少于 master 方案。"""
    early = benchmark_results["early"]["micro_batches_computed"]
    master = benchmark_results["master"]["micro_batches_computed"]
    assert early < master


def test_report(benchmark_results):
    """分列前反向算时及溢出检查用时（随测试报告输出）。"""
    for mode in ("early", "master"):
        res = benchmark_results[mode]
        print(
            f"\n[{mode}] 总计 {res['total_ms']} ms | 前反向 {res['fwd_bwd_ms']} ms | "
            f"溢出检查 {res['check_ms']} ms | 溢出 {res['overflows']} 次 | "
            f"峰值内存 {res['peak_rss_mib']} MiB"
        )
        assert res["fwd_bwd_ms"] > 0 and res["check_ms"] >= 0
