"""GPU计时工具

使用CUDA events进行精确的kernel耗时测量。
"""
import torch
import time
from typing import Callable, Dict, List, Any
from dataclasses import dataclass


@dataclass
class TimingResult:
    """计时结果"""
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    latencies_ms: List[float]


class Timer:
    """GPU计时器，使用cuda events"""

    def __init__(self, warmup: int = 10, repeat: int = 100):
        self.warmup = warmup
        self.repeat = repeat

    def measure(
        self,
        fn: Callable,
        inputs: Dict[str, Any],
    ) -> TimingResult:
        """测量算子执行时间

        Args:
            fn: 被测函数
            inputs: 输入字典

        Returns:
            TimingResult
        """
        # warmup
        for _ in range(self.warmup):
            fn(**inputs)
        torch.cuda.synchronize()

        # measure
        latencies = []
        for _ in range(self.repeat):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            fn(**inputs)
            end.record()

            torch.cuda.synchronize()
            latencies.append(start.elapsed_time(end))

        return TimingResult(
            mean_ms=sum(latencies) / len(latencies),
            std_ms=self._std(latencies),
            min_ms=min(latencies),
            max_ms=max(latencies),
            latencies_ms=latencies,
        )

    @staticmethod
    def _std(values: List[float]) -> float:
        if len(values) <= 1:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        return variance ** 0.5
