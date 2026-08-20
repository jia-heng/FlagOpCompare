#!/usr/bin/env python3
"""Flagtests - 单算子性能测试CLI

Usage:
    # FlagOS Docker环境
    python run.py --provider flagos --case cases/demo/swiglu.yaml

    # vLLM Docker环境
    python run.py --provider vllm --case cases/demo/swiglu.yaml

    # 批量运行目录
    python run.py --provider flagos --case-dir cases/demo/
"""
import argparse
import sys
from pathlib import Path

# 确保项目根目录在path中
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from framework.registry import import_all_operators
from framework.runner import Runner
from framework.reporter import Reporter


def create_provider(provider_name: str):
    """创建Provider实例"""
    if provider_name == "flagos":
        from providers.flagos_provider import FlagOSProvider
        return FlagOSProvider()
    elif provider_name == "vllm":
        from providers.vllm_provider import VLLMProvider
        return VLLMProvider()
    else:
        raise ValueError(f"Unknown provider: {provider_name}. Available: flagos, vllm")


def main():
    parser = argparse.ArgumentParser(description="Flagtests - 单算子性能测试")
    parser.add_argument(
        "--provider",
        type=str,
        required=True,
        choices=["flagos", "vllm"],
        help="Provider: flagos or vllm",
    )
    parser.add_argument(
        "--case",
        type=str,
        help="Single case file (yaml)",
    )
    parser.add_argument(
        "--case-dir",
        type=str,
        help="Case directory (runs all .yaml files)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for results (default: results/)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Warmup iterations (default: 10)",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=100,
        help="Repeat iterations (default: 100)",
    )

    args = parser.parse_args()

    if not args.case and not args.case_dir:
        parser.error("Must specify --case or --case-dir")

    # 导入所有算子
    print("\n[1/4] Importing operators...")
    import operators  # 触发自动导入
    import_all_operators()

    # 创建Provider
    print(f"\n[2/4] Setting up provider: {args.provider}")
    provider = create_provider(args.provider)
    provider.setup()

    # 创建Runner
    print(f"\n[3/4] Running benchmarks...")
    runner = Runner(provider, warmup=args.warmup, repeat=args.repeat)

    # 运行测试
    results = []
    if args.case:
        print(f"  Case file: {args.case}")
        results.extend(runner.run_case_file(args.case))
    elif args.case_dir:
        print(f"  Case directory: {args.case_dir}")
        results.extend(runner.run_case_dir(args.case_dir))

    if not results:
        print("\n  No results generated. Check if cases are valid.")
        return

    # 生成报告
    print(f"\n[4/4] Generating report...")
    reporter = Reporter(provider_name=args.provider)
    reporter.add_results(results)
    reporter.print_summary()

    # 保存JSON
    output_path = reporter.save(output_dir=args.output)
    print(f"\n  Results saved to: {output_path}")

    provider.teardown()


if __name__ == "__main__":
    main()
