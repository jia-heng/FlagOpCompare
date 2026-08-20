#!/usr/bin/env python3
"""结果对比工具

比较FlagOS和vLLM两个Provider的测试结果。

Usage:
    # 方式1：指定算子名，自动查找文件
    python compare.py --operator swiglu
    # 查找 results/swiglu_flagos.json 和 results/swiglu_vllm.json
    # 输出到 results/swiglu_comparison.json

    # 方式2：手动指定文件
    python compare.py --flagos results/swiglu_flagos.json --vllm results/swiglu_vllm.json
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Any


def load_result(file_path: str) -> dict:
    """加载结果JSON"""
    with open(file_path, "r") as f:
        return json.load(f)


def build_index(results: List[dict]) -> Dict[tuple, dict]:
    """构建(operator, workload) -> result的索引"""
    index = {}
    for r in results:
        key = (r["operator"], r["workload"])
        index[key] = r
    return index


def compare_results(flagos_file: str, vllm_file: str, output: str = None):
    """对比两个结果文件"""
    flagos_data = load_result(flagos_file)
    vllm_data = load_result(vllm_file)

    flagos_index = build_index(flagos_data["results"])
    vllm_index = build_index(vllm_data["results"])

    all_keys = set(flagos_index.keys()) | set(vllm_index.keys())

    print(f"\n{'='*80}")
    print(f"  Comparison: FlagOS vs vLLM")
    print(f"  FlagOS: {flagos_file}")
    print(f"  vLLM:   {vllm_file}")
    print(f"{'='*80}\n")

    comparison_results = []

    for operator, workload in sorted(all_keys):
        flagos_result = flagos_index.get((operator, workload))
        vllm_result = vllm_index.get((operator, workload))

        if flagos_result and vllm_result:
            flagos_time = flagos_result["performance"]["device_time"]["mean_ms"]
            vllm_time = vllm_result["performance"]["device_time"]["mean_ms"]
            speedup = vllm_time / flagos_time if flagos_time > 0 else 0

            flagos_gflops = flagos_result["performance"]["throughput"]["gflops"]
            vllm_gflops = vllm_result["performance"]["throughput"]["gflops"]

            comparison_results.append({
                "operator": operator,
                "workload": workload,
                "flagos": {
                    "time_ms": round(flagos_time, 4),
                    "gflops": round(flagos_gflops, 2),
                    "impl": flagos_result["impl_info"].get("source", "N/A"),
                },
                "vllm": {
                    "time_ms": round(vllm_time, 4),
                    "gflops": round(vllm_gflops, 2),
                    "impl": vllm_result["impl_info"].get("source", "N/A"),
                },
                "speedup": round(speedup, 2),
                "faster": "FlagOS" if speedup > 1 else "vLLM" if speedup < 1 else "Equal",
            })

            status = "🟢" if speedup > 1 else "🔴" if speedup < 0.9 else "🟡"
            print(f"{status} {operator:<25} {workload:<30}")
            print(f"    FlagOS: {flagos_time:>8.4f} ms  ({flagos_gflops:>8.2f} GFLOPS)")
            print(f"    vLLM:   {vllm_time:>8.4f} ms  ({vllm_gflops:>8.2f} GFLOPS)")
            print(f"    Speedup: {speedup:.2f}x ({comparison_results[-1]['faster']} faster)\n")

        elif flagos_result:
            print(f"⚠️  {operator:<25} {workload:<30}")
            print(f"    FlagOS: {flagos_result['performance']['device_time']['mean_ms']:.4f} ms")
            print(f"    vLLM:   [NOT TESTED]\n")

        elif vllm_result:
            print(f"⚠️  {operator:<25} {workload:<30}")
            print(f"    FlagOS: [NOT TESTED]")
            print(f"    vLLM:   {vllm_result['performance']['device_time']['mean_ms']:.4f} ms\n")

    valid_comparisons = [c for c in comparison_results if c["speedup"] is not None]
    if valid_comparisons:
        avg_speedup = sum(c["speedup"] for c in valid_comparisons) / len(valid_comparisons)
        faster_count = sum(1 for c in valid_comparisons if c["faster"] == "FlagOS")
        print(f"{'='*80}")
        print(f"  Summary:")
        print(f"    Total comparisons: {len(valid_comparisons)}")
        print(f"    FlagOS faster: {faster_count} / {len(valid_comparisons)}")
        print(f"    Average speedup: {avg_speedup:.2f}x")
        print(f"{'='*80}\n")

    if output:
        output_data = {
            "flagos_file": str(flagos_file),
            "vllm_file": str(vllm_file),
            "comparison": comparison_results,
            "summary": {
                "total": len(valid_comparisons),
                "flagos_faster_count": faster_count if valid_comparisons else 0,
                "average_speedup": round(avg_speedup, 2) if valid_comparisons else 0,
            },
        }
        with open(output, "w") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"  Comparison saved to: {output}")


def main():
    parser = argparse.ArgumentParser(description="对比FlagOS和vLLM性能结果")
    parser.add_argument(
        "--operator",
        type=str,
        help="算子名（自动查找 opname_flagos.json 和 opname_vllm.json）",
    )
    parser.add_argument(
        "--flagos",
        type=str,
        help="FlagOS结果JSON文件（手动指定）",
    )
    parser.add_argument(
        "--vllm",
        type=str,
        help="vLLM结果JSON文件（手动指定）",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="结果目录（默认: results/）",
    )

    args = parser.parse_args()

    # 确定文件路径
    if args.operator:
        results_dir = Path(args.results_dir)
        flagos_file = results_dir / f"{args.operator}_flagos.json"
        vllm_file = results_dir / f"{args.operator}_vllm.json"
        output_file = results_dir / f"{args.operator}_comparison.json"
    elif args.flagos and args.vllm:
        flagos_file = Path(args.flagos)
        vllm_file = Path(args.vllm)
        # 从文件名推断算子名
        op_name = flagos_file.stem.replace("_flagos", "")
        output_file = flagos_file.parent / f"{op_name}_comparison.json"
    else:
        parser.error("Must specify --operator or both --flagos and --vllm")

    # 检查文件存在
    if not flagos_file.exists():
        print(f"Error: FlagOS result file not found: {flagos_file}")
        print(f"  Run first: python run.py --provider flagos --case cases/.../xxx.yaml")
        return

    if not vllm_file.exists():
        print(f"Error: vLLM result file not found: {vllm_file}")
        print(f"  Run first: python run.py --provider vllm --case cases/.../xxx.yaml")
        return

    compare_results(str(flagos_file), str(vllm_file), str(output_file))


if __name__ == "__main__":
    main()
