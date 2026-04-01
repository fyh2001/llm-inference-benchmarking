#!/usr/bin/env python3
"""
自动遍历 QPS 进行压力测试，找到 P50 Latency ≤ 阈值时的最大可持续 QPS。

用法示例:
  python3 auto_qps_search.py \
    --api-base http://localhost:8000/v1 \
    --model osoleve/Qwen3.5-27B-Text-NVFP4-MTP \
    --qps-list 4 5 6 7 8 9 10 12 14

  python3 auto_qps_search.py \
    --api-base http://localhost:8000/v1 \
    --model osoleve/Qwen3.5-27B-Text-NVFP4-MTP \
    --qps-start 4 --qps-end 16 --qps-step 2
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def parse_json_results(json_path):
    """解析 online_replay.py 的 JSONL 输出，返回每轮的指标列表。"""
    rounds = []
    try:
        with open(json_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    rounds.append(record)
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        pass
    return rounds


def evaluate_results(rounds, p50_threshold, skip_rounds=1):
    """
    评估测试结果。
    返回 (passed, detail_dict)
      passed: 是否通过（P50 稳定且 ≤ 阈值）
      detail_dict: 详细信息
    """
    if len(rounds) <= skip_rounds:
        return False, {"reason": f"轮数不足，仅 {len(rounds)} 轮（需要跳过 {skip_rounds} 轮预热）"}

    valid_rounds = rounds[skip_rounds:]

    p50_values = []
    actual_qps_values = []
    success_rates = []
    output_tpm_values = []

    for r in valid_rounds:
        latency = r.get("Latency", {})
        p50 = latency.get("p50")
        if p50 is not None:
            p50_values.append(p50)

        aqps = r.get("actual_qps")
        if aqps is not None:
            actual_qps_values.append(aqps)

        sr = r.get("success_rate")
        if sr is not None:
            success_rates.append(sr)

        otpm = r.get("output_tokens_per_minute")
        if otpm is not None:
            output_tpm_values.append(otpm)

    if not p50_values:
        return False, {"reason": "无法解析 P50 Latency"}

    target_qps = rounds[0].get("target_qps", "?")
    max_p50 = max(p50_values)
    avg_p50 = sum(p50_values) / len(p50_values)
    avg_actual_qps = sum(actual_qps_values) / len(actual_qps_values) if actual_qps_values else 0
    avg_success_rate = sum(success_rates) / len(success_rates) if success_rates else 0
    avg_output_tpm = sum(output_tpm_values) / len(output_tpm_values) if output_tpm_values else 0

    # 检查 P50 是否持续上升（最后一轮比第一轮高 15% 以上）
    is_climbing = False
    if len(p50_values) >= 2:
        first_p50 = p50_values[0]
        last_p50 = p50_values[-1]
        if first_p50 > 0 and (last_p50 - first_p50) / first_p50 > 0.15:
            is_climbing = True

    detail = {
        "target_qps": target_qps,
        "actual_qps_avg": round(avg_actual_qps, 2),
        "p50_values": [round(v, 3) for v in p50_values],
        "p50_avg": round(avg_p50, 3),
        "p50_max": round(max_p50, 3),
        "success_rate_avg": round(avg_success_rate, 2),
        "output_tokens_per_minute": round(avg_output_tpm, 1),
        "is_climbing": is_climbing,
        "total_rounds": len(rounds),
        "valid_rounds": len(valid_rounds),
    }

    # 判定条件
    all_under_threshold = max_p50 <= p50_threshold
    stable = not is_climbing
    high_success = avg_success_rate >= 99.0
    qps_close = avg_actual_qps >= target_qps * 0.90 if isinstance(target_qps, (int, float)) else True

    passed = all_under_threshold and stable and high_success and qps_close

    if not all_under_threshold:
        detail["fail_reason"] = f"P50 最大值 {max_p50:.3f}s > {p50_threshold}s"
    elif not stable:
        detail["fail_reason"] = f"P50 持续上升: {p50_values[0]:.3f}s → {p50_values[-1]:.3f}s"
    elif not high_success:
        detail["fail_reason"] = f"成功率 {avg_success_rate:.1f}% < 99%"
    elif not qps_close:
        detail["fail_reason"] = f"实际 QPS {avg_actual_qps:.2f} 远低于目标 {target_qps}"

    return passed, detail


def run_single_test(qps, args, output_dir):
    """运行单次 QPS 测试。"""
    sample_end = min(qps * 0.02, 1.0)
    json_output = os.path.join(output_dir, f"results_qps{qps}.jsonl")

    # 清理旧结果文件
    if os.path.exists(json_output):
        os.remove(json_output)

    cmd = [
        sys.executable, args.script,
        "--input", args.input,
        "--replay-mode", "qps",
        "--target-qps", str(qps),
        "--sample-range", "0.0", f"{sample_end:.4f}",
        "--api-base", args.api_base,
        "--model", args.model,
        "--round-duration", str(args.round_duration),
        "--json-output", json_output,
    ]

    if args.max_tokens:
        cmd.extend(["--max-tokens", str(args.max_tokens)])
    if args.gpu_indices:
        cmd.extend(["--gpu-indices", args.gpu_indices])

    log_file = os.path.join(output_dir, f"console_qps{qps}.log")

    print(f"\n{'='*70}")
    print(f"  测试 QPS = {qps}  |  sample-range = [0.0, {sample_end:.4f})  |  round-duration = {args.round_duration}s")
    print(f"  命令: {' '.join(cmd)}")
    print(f"  终端日志: {log_file}")
    print(f"{'='*70}\n")

    try:
        with open(log_file, "w") as lf:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in process.stdout:
                sys.stdout.write(line)
                lf.write(line)
            process.wait(timeout=args.round_duration * 10 + 60)
    except subprocess.TimeoutExpired:
        process.kill()
        print(f"\n[WARN] QPS={qps} 测试超时，跳过")
        return None
    except KeyboardInterrupt:
        process.kill()
        print(f"\n[INFO] 用户中断")
        raise

    return json_output


def print_summary(all_results, p50_threshold):
    """打印汇总表格。"""
    print(f"\n{'='*90}")
    print(f"  汇总结果  (P50 Latency 阈值: {p50_threshold}s)")
    print(f"{'='*90}")

    header = f"{'QPS':>6} | {'结果':>6} | {'P50 Avg':>9} | {'P50 Max':>9} | {'Actual QPS':>11} | {'成功率':>8} | {'Output TPM':>11} | {'P50 趋势'}"
    print(header)
    print("-" * 90)

    best_qps = None
    best_output_tpm = 0

    for qps, passed, detail in all_results:
        status = " PASS" if passed else " FAIL"
        p50_avg = detail.get("p50_avg", -1)
        p50_max = detail.get("p50_max", -1)
        actual_qps = detail.get("actual_qps_avg", -1)
        success_rate = detail.get("success_rate_avg", -1)
        output_tpm = detail.get("output_tokens_per_minute", -1)
        p50_values = detail.get("p50_values", [])
        is_climbing = detail.get("is_climbing", False)

        trend = " → ".join([f"{v:.2f}" for v in p50_values]) if p50_values else "N/A"
        if is_climbing:
            trend += " (↑上升)"

        print(
            f"{qps:>6} | {status:>6} | {p50_avg:>8.3f}s | {p50_max:>8.3f}s | "
            f"{actual_qps:>10.2f} | {success_rate:>7.1f}% | {output_tpm:>10.0f} | {trend}"
        )

        if passed:
            if output_tpm > best_output_tpm:
                best_output_tpm = output_tpm
                best_qps = qps

    print("-" * 90)

    if best_qps is not None:
        print(f"\n  >>> 最大可持续 QPS: {best_qps}  (P50 ≤ {p50_threshold}s, Output TPM ≈ {best_output_tpm:.0f})")
    else:
        print(f"\n  >>> 所有测试的 QPS 均未通过 P50 ≤ {p50_threshold}s 的稳定性要求")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="自动遍历 QPS 压力测试，找到最大可持续 QPS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument("--api-base", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--model", type=str, default="Nitral-AI/Captain-Eris_Violet-V0.420-12B")
    parser.add_argument("--input", type=str, default="replay-logs-origin.log",
                        help="日志文件路径")
    parser.add_argument("--script", type=str, default="online_replay.py",
                        help="online_replay.py 脚本路径")
    parser.add_argument("--round-duration", type=int, default=30,
                        help="每轮统计时长（秒）")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--gpu-indices", type=str, default=None)
    parser.add_argument("--p50-threshold", type=float, default=6.5,
                        help="P50 Latency 阈值（秒）")
    parser.add_argument("--cooldown", type=int, default=15,
                        help="每轮测试间的冷却时间（秒）")
    parser.add_argument("--output-dir", type=str, default="qps_search_results",
                        help="结果输出根目录（实际存放到 <output-dir>/<model-name>/ 下）")
    parser.add_argument("--skip-rounds", type=int, default=1,
                        help="跳过前 N 轮作为预热（默认 1）")
    parser.add_argument("--early-stop", action="store_true",
                        help="连续 2 次失败后提前停止")

    qps_group = parser.add_mutually_exclusive_group(required=True)
    qps_group.add_argument("--qps-list", type=float, nargs="+",
                           help="要测试的 QPS 列表，如 4 5 6 7 8 10 12")
    qps_group.add_argument("--qps-start", type=float,
                           help="QPS 起始值（与 --qps-end 配合使用）")

    parser.add_argument("--qps-end", type=float, default=20,
                        help="QPS 结束值")
    parser.add_argument("--qps-step", type=float, default=1,
                        help="QPS 步长")

    args = parser.parse_args()

    if args.qps_list:
        qps_values = sorted(args.qps_list)
    else:
        if args.qps_start is None:
            parser.error("--qps-start 和 --qps-end 必须同时指定")
        qps_values = []
        q = args.qps_start
        while q <= args.qps_end + 1e-9:
            qps_values.append(round(q, 2))
            q += args.qps_step

    # 用模型名作为子目录（把 / 替换成 _，避免路径问题）
    model_dir_name = args.model.replace("/", "_")
    args.output_dir = os.path.join(args.output_dir, model_dir_name)
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"自动 QPS 压力测试")
    print(f"  模型: {args.model}")
    print(f"  API: {args.api_base}")
    print(f"  日志: {args.input}")
    print(f"  P50 阈值: {args.p50_threshold}s")
    print(f"  Round Duration: {args.round_duration}s")
    print(f"  待测 QPS: {qps_values}")
    print(f"  冷却时间: {args.cooldown}s")
    print(f"  预热跳过: {args.skip_rounds} 轮")
    print(f"  Early Stop: {args.early_stop}")
    print()

    all_results = []
    consecutive_failures = 0

    for i, qps in enumerate(qps_values):
        try:
            json_path = run_single_test(qps, args, args.output_dir)
        except KeyboardInterrupt:
            print("\n[INFO] 用户中断，输出已完成的结果...")
            break

        if json_path is None:
            all_results.append((qps, False, {"reason": "测试超时或异常"}))
            consecutive_failures += 1
        else:
            rounds = parse_json_results(json_path)
            passed, detail = evaluate_results(rounds, args.p50_threshold, args.skip_rounds)
            all_results.append((qps, passed, detail))

            status = "PASS ✓" if passed else "FAIL ✗"
            print(f"\n  [QPS={qps}] {status}")
            if "fail_reason" in detail:
                print(f"    原因: {detail['fail_reason']}")
            print(f"    P50: {detail.get('p50_values', [])}")
            print(f"    Actual QPS: {detail.get('actual_qps_avg', '?')}")
            print(f"    成功率: {detail.get('success_rate_avg', '?')}%")

            if passed:
                consecutive_failures = 0
            else:
                consecutive_failures += 1

        if args.early_stop and consecutive_failures >= 2:
            print(f"\n[INFO] 连续 {consecutive_failures} 次失败，提前停止")
            break

        if i < len(qps_values) - 1:
            print(f"\n  冷却 {args.cooldown} 秒...")
            try:
                time.sleep(args.cooldown)
            except KeyboardInterrupt:
                print("\n[INFO] 用户中断，输出已完成的结果...")
                break

    # 保存汇总 JSON
    summary_path = os.path.join(args.output_dir, "summary.json")
    summary_data = []
    for qps, passed, detail in all_results:
        summary_data.append({"qps": qps, "passed": passed, **detail})
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)

    print_summary(all_results, args.p50_threshold)
    print(f"  详细结果已保存到: {args.output_dir}/")
    print(f"  汇总文件: {summary_path}")


if __name__ == "__main__":
    main()
