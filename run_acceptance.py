"""一键验收：正确性测试（pytest）+ 性能基准（两路方案分项计时/内存）。

用法：python3 run_acceptance.py
"""

import subprocess
import sys

import pytest


def main() -> int:
    print("=" * 72)
    print("第一部分：正确性验收（微批切分贴合 / 溢出回退零污染 / 漏报复现 / 调度台）")
    print("=" * 72, flush=True)
    rc = pytest.main(["-v", "tests/", "-x", "--tb=short",
                      "--ignore=tests/test_performance.py"])
    if rc != 0:
        return rc

    print(flush=True)
    print("=" * 72)
    print("第二部分：性能验收（2048 条 × 8 微批 × 24 步，穿插起弧溢出与重算）")
    print("=" * 72, flush=True)
    proc = subprocess.run([sys.executable, "benchmark.py"], check=False)
    if proc.returncode != 0:
        return proc.returncode

    print(flush=True)
    print("=" * 72)
    print("第三部分：性能预算断言（1400 ms / 360 MiB，子进程内执行）")
    print("=" * 72, flush=True)
    return pytest.main(["-v", "tests/test_performance.py", "--tb=short"])


if __name__ == "__main__":
    sys.exit(main())
