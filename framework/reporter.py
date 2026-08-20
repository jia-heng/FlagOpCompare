"""结果报告生成"""
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import torch


class Reporter:
    """JSON结果报告生成器"""

    def __init__(self, provider_name: str, env_info: Dict[str, Any] = None):
        self.provider_name = provider_name
        self.env_info = env_info or {}
        self.results = []

    def add_results(self, results: list):
        """添加BenchmarkResult列表"""
        self.results.extend(results)

    def build_report(self) -> dict:
        """构建完整报告"""
        return {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "provider": self.provider_name,
                "num_operators": len(set(r.operator for r in self.results)),
                "num_workloads": len(self.results),
            },
            "environment": self._collect_env(),
            "results": [r.to_dict() for r in self.results],
        }

    def save(self, output_dir: str = None, operator_name: str = None) -> str:
        """保存JSON报告

        Args:
            output_dir: 输出目录
            operator_name: 算子名（用于文件名）
        """
        if output_dir is None:
            output_dir = Path(__file__).parent.parent / "results"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 文件名格式: opname_provider.json
        if operator_name is None:
            # 从results推断算子名（取第一个）
            if self.results:
                operator_name = self.results[0].operator
            else:
                operator_name = "unknown"

        filename = f"{operator_name}_{self.provider_name}.json"
        filepath = output_dir / filename

        report = self.build_report()
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        return str(filepath)

    def print_summary(self):
        """打印摘要"""
        print(f"\n{'='*60}")
        print(f"  Provider: {self.provider_name}")
        print(f"  Total workloads: {len(self.results)}")
        print(f"{'='*60}")
        print(f"  {'Operator':<20} {'Workload':<30} {'Mean(ms)':<12} {'GFLOPs':<10}")
        print(f"  {'-'*72}")
        for r in self.results:
            d = r.to_dict()
            perf = d["performance"]
            print(
                f"  {d['operator']:<20} "
                f"{d['workload']:<30} "
                f"{perf['device_time']['mean_ms']:<12.4f} "
                f"{perf['throughput']['gflops']:<10.2f}"
            )

    def _collect_env(self) -> dict:
        """收集环境信息"""
        env = {
            "python_version": self._get_python_version(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda or "N/A",
        }
        if torch.cuda.is_available():
            env["gpu_name"] = torch.cuda.get_device_name(0)
            env["gpu_count"] = torch.cuda.device_count()
            props = torch.cuda.get_device_properties(0)
            env["gpu_memory_gb"] = round(props.total_memory / (1024**3), 1)
        env.update(self.env_info)
        return env

    @staticmethod
    def _get_python_version() -> str:
        import sys
        return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
