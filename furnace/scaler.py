"""动态溢出缩放器（Dynamic Overflow Scaler）。

半精度（fp16）可表示区间有限（最大约 65504，最小正次正规数约 6e-8），
梯度乘上缩放倍数后若顶破上限即产生 inf，若缩得太小又会把微弱梯度压成 0。
本缩放器按窗口成败反馈动态调节：

* 窗口内任一微批溢出 -> ``on_overflow``：倍数乘 backoff_factor 下调，连胜清零；
* 窗口成功且连续 growth_interval 次成功 -> 倍数乘 growth_factor 上调，
  让微弱梯度重新获得足够动态范围，避免长期低位运行导致半精度下溢。
"""

from __future__ import annotations


class DynamicOverflowScaler:
    def __init__(
        self,
        init_scale: float = 2.0**13,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2,
        min_scale: float = 1.0,
        max_scale: float = 2.0**15,
    ) -> None:
        if not 0.0 < backoff_factor < 1.0:
            raise ValueError("backoff_factor 须落在 (0, 1)")
        if growth_factor <= 1.0:
            raise ValueError("growth_factor 须大于 1")
        self.scale = float(init_scale)
        self.growth_factor = float(growth_factor)
        self.backoff_factor = float(backoff_factor)
        self.growth_interval = int(growth_interval)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self._good_streak = 0

    def on_overflow(self) -> float:
        """窗口溢出：立即降倍，连胜清零。返回新倍数。"""
        self.scale = max(self.min_scale, self.scale * self.backoff_factor)
        self._good_streak = 0
        return self.scale

    def on_success(self) -> float:
        """窗口成功：累计连胜，到达间隔后升倍（不超过上限）。"""
        self._good_streak += 1
        if self._good_streak >= self.growth_interval:
            self.scale = min(self.max_scale, self.scale * self.growth_factor)
            self._good_streak = 0
        return self.scale

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (
            f"DynamicOverflowScaler(scale={self.scale:g}, "
            f"interval={self.growth_interval}, "
            f"range=[{self.min_scale:g}, {self.max_scale:g}])"
        )
