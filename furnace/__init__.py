"""炼钢电炉过载诊断：动态溢出缩放 + 多步微批累积训练组件。"""

from .baseline import FP32Baseline
from .data import ArcRound, inject_arc, make_arc_batch, make_dataset, split_equal, split_sizes
from .legacy import LegacyHalfTrainer
from .model import build_trip_net, overload_score
from .scaler import DynamicOverflowScaler
from .trainer import HalfAccumTrainer, TrainerStats

__all__ = [
    "ArcRound",
    "DynamicOverflowScaler",
    "FP32Baseline",
    "HalfAccumTrainer",
    "LegacyHalfTrainer",
    "TrainerStats",
    "build_trip_net",
    "inject_arc",
    "make_arc_batch",
    "make_dataset",
    "overload_score",
    "split_equal",
    "split_sizes",
]
