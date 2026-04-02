#!/usr/bin/env python3
"""
自动搜索 QPS 进行压力测试，找到 P50 Latency ≤ 阈值时的最大可持续 QPS。

支持三种搜索模式:
  - linear:  线性遍历（默认），逐个 QPS 测试
  - binary:  二分搜索，O(log N) 快速定位
  - hybrid:  先粗粒度二分定位范围，再细粒度线性精确搜索（推荐）

用法示例:
  # 线性遍历
  python3 auto_qps_search.py \
    --model osoleve/Qwen3.5-27B-Text-NVFP4-MTP \
    --qps-list 4 5 6 7 8 9 10 12 14

  # 二分搜索（快速定位）
  python3 auto_qps_search.py \
    --model osoleve/Qwen3.5-27B-Text-NVFP4-MTP \
    --search-mode binary --qps-start 1 --qps-end 20 --qps-step 1

  # 混合搜索（推荐，兼顾速度和精度）
  python3 auto_qps_search.py \
    --model osoleve/Qwen3.5-27B-Text-NVFP4-MTP \
    --search-mode hybrid --qps-start 1 --qps-end 20 --qps-step 1
"""

import argparse
import json
import os
import re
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


def evaluate_results(rounds, p50_threshold, eval_last_n=2):
    """
    评估测试结果。只看最后 eval_last_n 轮来判定稳定性。
    返回 (passed, detail_dict)
      passed: 是否通过（最后几轮 P50 稳定且 ≤ 阈值）
      detail_dict: 详细信息
    """
    if len(rounds) < 2:
        return False, {"reason": f"轮数不足，仅 {len(rounds)} 轮（至少需要 2 轮）"}

    # 提取所有轮次的 P50 用于展示
    all_p50 = []
    for r in rounds:
        latency = r.get("Latency", {})
        p50 = latency.get("p50")
        if p50 is not None:
            all_p50.append(p50)

    if not all_p50:
        return False, {"reason": "无法解析 P50 Latency"}

    # 只用最后 eval_last_n 轮来做判定
    eval_rounds = rounds[-eval_last_n:]

    p50_values = []
    actual_qps_values = []
    success_rates = []
    output_tpm_values = []
    gpu_util_values = []
    gpu_mem_used_values = []
    gpu_mem_peak_values = []
    gpu_mem_total_values = []
    gpu_power_avg_values = []
    gpu_power_peak_values = []
    gpu_power_limit_values = []

    for r in eval_rounds:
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

        for key, lst in [
            ("gpu_utilization_avg", gpu_util_values),
            ("gpu_memory_used_avg_gb", gpu_mem_used_values),
            ("gpu_memory_peak_gb", gpu_mem_peak_values),
            ("gpu_memory_total_gb", gpu_mem_total_values),
            ("gpu_power_avg_w", gpu_power_avg_values),
            ("gpu_power_peak_w", gpu_power_peak_values),
            ("gpu_power_limit_w", gpu_power_limit_values),
        ]:
            v = r.get(key)
            if v is not None:
                lst.append(v)

    if not p50_values:
        return False, {"reason": "无法解析最后几轮的 P50 Latency"}

    target_qps = rounds[0].get("target_qps", "?")
    max_p50 = max(p50_values)
    avg_p50 = sum(p50_values) / len(p50_values)
    avg_actual_qps = sum(actual_qps_values) / len(actual_qps_values) if actual_qps_values else 0
    avg_success_rate = sum(success_rates) / len(success_rates) if success_rates else 0
    avg_output_tpm = sum(output_tpm_values) / len(output_tpm_values) if output_tpm_values else 0

    # 检查最后几轮 P50 是否在上升
    is_climbing = False
    if len(p50_values) >= 2:
        first_p50 = p50_values[0]
        last_p50 = p50_values[-1]
        if first_p50 > 0 and (last_p50 - first_p50) / first_p50 > 0.15:
            is_climbing = True

    def _safe_avg(lst):
        return sum(lst) / len(lst) if lst else None

    def _safe_max(lst):
        return max(lst) if lst else None

    mfu_values = []
    mbu_values = []
    for r in eval_rounds:
        if r.get("mfu_percent") is not None:
            mfu_values.append(r["mfu_percent"])
        if r.get("mbu_percent") is not None:
            mbu_values.append(r["mbu_percent"])

    gpu_detail = {}
    if gpu_util_values:
        gpu_detail["gpu_utilization_avg"] = round(_safe_avg(gpu_util_values), 1)
    if gpu_mem_used_values:
        gpu_detail["gpu_memory_used_avg_gb"] = round(_safe_avg(gpu_mem_used_values), 2)
    if gpu_mem_peak_values:
        gpu_detail["gpu_memory_peak_gb"] = round(_safe_max(gpu_mem_peak_values), 2)
    if gpu_mem_total_values:
        gpu_detail["gpu_memory_total_gb"] = round(_safe_avg(gpu_mem_total_values), 2)
    if gpu_power_avg_values:
        gpu_detail["gpu_power_avg_w"] = round(_safe_avg(gpu_power_avg_values), 1)
    if gpu_power_peak_values:
        gpu_detail["gpu_power_peak_w"] = round(_safe_max(gpu_power_peak_values), 1)
    if gpu_power_limit_values:
        gpu_detail["gpu_power_limit_w"] = round(_safe_avg(gpu_power_limit_values), 1)
    if mfu_values:
        gpu_detail["mfu_percent"] = round(_safe_avg(mfu_values), 4)
    if mbu_values:
        gpu_detail["mbu_percent"] = round(_safe_avg(mbu_values), 4)

    detail = {
        "target_qps": target_qps,
        "actual_qps_avg": round(avg_actual_qps, 2),
        "all_p50": [round(v, 3) for v in all_p50],
        "p50_values": [round(v, 3) for v in p50_values],
        "p50_avg": round(avg_p50, 3),
        "p50_max": round(max_p50, 3),
        "success_rate_avg": round(avg_success_rate, 2),
        "output_tokens_per_minute": round(avg_output_tpm, 1),
        "is_climbing": is_climbing,
        "total_rounds": len(rounds),
        "eval_rounds": len(eval_rounds),
        **gpu_detail,
    }

    # 判定条件：只看最后几轮（is_climbing 仅作为参考信息，不影响 pass/fail）
    all_under_threshold = max_p50 <= p50_threshold
    high_success = avg_success_rate >= 99.0
    qps_close = avg_actual_qps >= target_qps * 0.90 if isinstance(target_qps, (int, float)) else True

    passed = all_under_threshold and high_success and qps_close

    if not all_under_threshold:
        detail["fail_reason"] = f"最后{len(p50_values)}轮 P50 最大值 {max_p50:.3f}s > {p50_threshold}s"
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

    if args.max_rounds:
        cmd.extend(["--max-rounds", str(args.max_rounds)])
    if args.max_tokens:
        cmd.extend(["--max-tokens", str(args.max_tokens)])
    if args.gpu_indices:
        cmd.extend(["--gpu-indices", args.gpu_indices])
    if args.num_active_params is not None:
        cmd.extend(["--num-active-params", str(args.num_active_params)])
        cmd.extend(["--bytes-per-param", str(args.bytes_per_param)])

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


def _run_and_evaluate(qps, args, all_results):
    """运行单次测试并评估结果，返回 (passed, detail)。结果自动追加到 all_results。"""
    json_path = run_single_test(qps, args, args.output_dir)

    if json_path is None:
        detail = {"reason": "测试超时或异常"}
        all_results.append((qps, False, detail))
        return False, detail

    rounds = parse_json_results(json_path)
    passed, detail = evaluate_results(rounds, args.p50_threshold, args.eval_last_n)
    all_results.append((qps, passed, detail))
    _print_test_result(qps, passed, detail)
    return passed, detail


def _print_test_result(qps, passed, detail):
    """打印单次测试的结果摘要。"""
    status = "PASS" if passed else "FAIL"
    print(f"\n  [QPS={qps}] {status}")
    if "fail_reason" in detail:
        print(f"    原因: {detail['fail_reason']}")
    print(f"    全部 P50: {detail.get('all_p50', [])}")
    print(f"    评估 P50: {detail.get('p50_values', [])} (最后 {detail.get('eval_rounds', '?')} 轮)")
    print(f"    Actual QPS: {detail.get('actual_qps_avg', '?')}")
    print(f"    成功率: {detail.get('success_rate_avg', '?')}%")
    if detail.get("gpu_utilization_avg") is not None:
        gpu_mem_info = ""
        if detail.get("gpu_memory_used_avg_gb") is not None:
            gpu_mem_info = f"{detail['gpu_memory_used_avg_gb']:.2f}GB (峰值 {detail.get('gpu_memory_peak_gb', 0):.2f}GB / 总计 {detail.get('gpu_memory_total_gb', 0):.0f}GB)"
        gpu_power_info = ""
        if detail.get("gpu_power_avg_w") is not None:
            gpu_power_info = f", 功耗 {detail['gpu_power_avg_w']:.0f}W (峰值 {detail.get('gpu_power_peak_w', 0):.0f}W)"
        print(f"    GPU 利用率: {detail['gpu_utilization_avg']:.1f}%  |  显存: {gpu_mem_info}{gpu_power_info}")
    if detail.get("mfu_percent") is not None or detail.get("mbu_percent") is not None:
        mfu_str = f"MFU={detail['mfu_percent']:.2f}%" if detail.get("mfu_percent") is not None else ""
        mbu_str = f"MBU={detail['mbu_percent']:.2f}%" if detail.get("mbu_percent") is not None else ""
        print(f"    {mfu_str}  {mbu_str}")


def _cooldown(args):
    """冷却等待。返回 True 表示被用户中断。"""
    print(f"\n  冷却 {args.cooldown} 秒...")
    try:
        time.sleep(args.cooldown)
        return False
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
        return True


def search_linear(qps_values, args):
    """线性遍历搜索。"""
    all_results = []
    consecutive_failures = 0

    for i, qps in enumerate(qps_values):
        try:
            passed, detail = _run_and_evaluate(qps, args, all_results)
        except KeyboardInterrupt:
            print("\n[INFO] 用户中断，输出已完成的结果...")
            break

        if passed:
            consecutive_failures = 0
        else:
            consecutive_failures += 1

        if args.early_stop and consecutive_failures >= 2:
            print(f"\n[INFO] 连续 {consecutive_failures} 次失败，提前停止")
            break

        if i < len(qps_values) - 1:
            if _cooldown(args):
                break

    return all_results


def search_binary(args):
    """二分搜索：在 [qps_start, qps_end] 之间用二分法找最大可持续 QPS。"""
    low = args.qps_start
    high = args.qps_end
    step = args.qps_step
    all_results = []
    best_passed_qps = None
    iteration = 0

    print(f"  二分搜索范围: [{low}, {high}], 精度: {step}")

    while high - low >= step - 1e-9:
        mid = round((low + high) / 2 / step) * step
        mid = round(mid, 2)
        tested = {r[0] for r in all_results}
        if mid in tested:
            break

        iteration += 1
        print(f"\n  >>> 二分第 {iteration} 轮: [{low}, {high}] → 测试 QPS={mid}")

        try:
            passed, detail = _run_and_evaluate(mid, args, all_results)
        except KeyboardInterrupt:
            print("\n[INFO] 用户中断，输出已完成的结果...")
            break

        if passed:
            best_passed_qps = mid
            low = mid + step
        else:
            high = mid - step

        if high - low >= step - 1e-9:
            if _cooldown(args):
                break

    if best_passed_qps is not None:
        print(f"\n  >>> 二分搜索结束: 最大可持续 QPS ≈ {best_passed_qps}")
    else:
        print(f"\n  >>> 二分搜索结束: 未找到可通过的 QPS")

    all_results.sort(key=lambda x: x[0])
    return all_results


def search_hybrid(args):
    """混合搜索：先粗粒度二分定位范围，再细粒度线性精确搜索。"""
    low = args.qps_start
    high = args.qps_end
    fine_step = args.qps_step
    coarse_step = max(fine_step * 4, round((high - low) / 5, 1))
    coarse_step = round(coarse_step / fine_step) * fine_step

    all_results = []
    best_passed_qps = None
    iteration = 0
    interrupted = False

    print(f"  混合搜索: 粗粒度二分 (步长={coarse_step}) + 细粒度线性 (步长={fine_step})")
    print(f"  搜索范围: [{low}, {high}]")

    # ---- 阶段 1：粗粒度二分 ----
    print(f"\n{'='*60}")
    print(f"  阶段 1/2：粗粒度二分搜索")
    print(f"{'='*60}")

    coarse_low = low
    coarse_high = high

    while coarse_high - coarse_low >= coarse_step - 1e-9:
        mid = round((coarse_low + coarse_high) / 2 / coarse_step) * coarse_step
        mid = round(mid, 2)
        mid = max(low, min(high, mid))

        tested = {r[0] for r in all_results}
        if mid in tested:
            break

        iteration += 1
        print(f"\n  >>> 粗二分第 {iteration} 轮: [{coarse_low}, {coarse_high}] → 测试 QPS={mid}")

        try:
            passed, detail = _run_and_evaluate(mid, args, all_results)
        except KeyboardInterrupt:
            print("\n[INFO] 用户中断，输出已完成的结果...")
            interrupted = True
            break

        if passed:
            best_passed_qps = mid
            coarse_low = mid + coarse_step
        else:
            coarse_high = mid - coarse_step

        if coarse_high - coarse_low >= coarse_step - 1e-9:
            if _cooldown(args):
                interrupted = True
                break

    if not interrupted:
        # 确定细搜索范围
        if best_passed_qps is not None:
            fine_low = max(low, best_passed_qps - coarse_step + fine_step)
            fine_high = min(high, best_passed_qps + coarse_step)
        else:
            fine_low = low
            fine_high = min(low + coarse_step, high)

        fine_low = round(fine_low, 2)
        fine_high = round(fine_high, 2)

        print(f"\n  粗二分结果: 最佳 QPS ≈ {best_passed_qps}, 细搜索范围: [{fine_low}, {fine_high}]")

        # ---- 阶段 2：细粒度线性 ----
        print(f"\n{'='*60}")
        print(f"  阶段 2/2：细粒度线性搜索 [{fine_low}, {fine_high}], 步长={fine_step}")
        print(f"{'='*60}")

        tested = {r[0] for r in all_results}
        fine_qps_values = []
        q = fine_low
        while q <= fine_high + 1e-9:
            qv = round(q, 2)
            if qv not in tested:
                fine_qps_values.append(qv)
            q += fine_step

        consecutive_failures = 0
        for i, qps in enumerate(fine_qps_values):
            try:
                passed, detail = _run_and_evaluate(qps, args, all_results)
            except KeyboardInterrupt:
                print("\n[INFO] 用户中断，输出已完成的结果...")
                break

            if passed:
                best_passed_qps = max(best_passed_qps or 0, qps)
                consecutive_failures = 0
            else:
                consecutive_failures += 1

            if consecutive_failures >= 2:
                print(f"\n[INFO] 细搜索连续 2 次失败，提前停止")
                break

            if i < len(fine_qps_values) - 1:
                if _cooldown(args):
                    break

    if best_passed_qps is not None:
        print(f"\n  >>> 混合搜索结束: 最大可持续 QPS ≈ {best_passed_qps}")
    else:
        print(f"\n  >>> 混合搜索结束: 未找到可通过的 QPS")

    all_results.sort(key=lambda x: x[0])
    return all_results


def print_summary(all_results, p50_threshold):
    """打印汇总表格。"""
    print(f"\n{'='*90}")
    print(f"  汇总结果  (P50 Latency 阈值: {p50_threshold}s)")
    print(f"{'='*90}")

    has_gpu = any(detail.get("gpu_utilization_avg") is not None for _, _, detail in all_results)
    has_mfu_mbu = any(detail.get("mfu_percent") is not None or detail.get("mbu_percent") is not None for _, _, detail in all_results)

    header = (
        f"{'QPS':>6} | {'结果':>6} | {'P50 Avg':>9} | {'P50 Max':>9} | {'Actual QPS':>11} | "
        f"{'成功率':>8} | {'Output TPM':>11}"
    )
    if has_gpu:
        header += f" | {'GPU%':>5} | {'VRAM Used':>10} | {'VRAM Peak':>10} | {'Power':>7}"
    if has_mfu_mbu:
        header += f" | {'MFU%':>6} | {'MBU%':>6}"
    header += " | P50 趋势"
    print(header)

    sep_len = 100 + (42 if has_gpu else 0) + (17 if has_mfu_mbu else 0)
    print("-" * sep_len)

    best_qps = None
    best_output_tpm = 0

    for qps, passed, detail in all_results:
        status = " PASS" if passed else " FAIL"
        p50_avg = detail.get("p50_avg", -1)
        p50_max = detail.get("p50_max", -1)
        actual_qps = detail.get("actual_qps_avg", -1)
        success_rate = detail.get("success_rate_avg", -1)
        output_tpm = detail.get("output_tokens_per_minute", -1)
        all_p50 = detail.get("all_p50", [])
        p50_values = detail.get("p50_values", [])
        is_climbing = detail.get("is_climbing", False)

        if all_p50:
            eval_start = len(all_p50) - len(p50_values)
            parts = []
            for i, v in enumerate(all_p50):
                if i < eval_start:
                    parts.append(f"({v:.2f})")
                else:
                    parts.append(f"{v:.2f}")
            trend = " → ".join(parts)
        else:
            trend = "N/A"
        if is_climbing:
            trend += " (↑上升)"

        line = (
            f"{qps:>6} | {status:>6} | {p50_avg:>8.3f}s | {p50_max:>8.3f}s | "
            f"{actual_qps:>10.2f} | {success_rate:>7.1f}% | {output_tpm:>10.0f}"
        )
        if has_gpu:
            gpu_util = detail.get("gpu_utilization_avg")
            gpu_mem_used = detail.get("gpu_memory_used_avg_gb")
            gpu_mem_peak = detail.get("gpu_memory_peak_gb")
            gpu_mem_total = detail.get("gpu_memory_total_gb")
            gpu_power = detail.get("gpu_power_avg_w")

            gpu_str = f"{gpu_util:>5.1f}" if gpu_util is not None else f"{'N/A':>5}"
            mem_used_str = f"{gpu_mem_used:>.2f}/{gpu_mem_total:.0f}G" if gpu_mem_used is not None and gpu_mem_total is not None else "N/A"
            mem_peak_str = f"{gpu_mem_peak:>.2f}/{gpu_mem_total:.0f}G" if gpu_mem_peak is not None and gpu_mem_total is not None else "N/A"
            power_str = f"{gpu_power:>.0f}W" if gpu_power is not None else "N/A"
            line += f" | {gpu_str} | {mem_used_str:>10} | {mem_peak_str:>10} | {power_str:>7}"
        if has_mfu_mbu:
            mfu = detail.get("mfu_percent")
            mbu = detail.get("mbu_percent")
            mfu_str = f"{mfu:>6.2f}" if mfu is not None else f"{'N/A':>6}"
            mbu_str = f"{mbu:>6.2f}" if mbu is not None else f"{'N/A':>6}"
            line += f" | {mfu_str} | {mbu_str}"
        line += f" | {trend}"
        print(line)

        if passed:
            if output_tpm > best_output_tpm:
                best_output_tpm = output_tpm
                best_qps = qps

    print("-" * sep_len)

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
    parser.add_argument("--max-rounds", type=int, default=3,
                        help="每个 QPS 测试的最大轮数（默认 3）")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--gpu-indices", type=str, default=None)
    parser.add_argument("--num-active-params", type=float, default=None,
                        help="模型激活参数量（单位: 十亿/Billion）。MoE 模型填激活参数量。用于计算 MFU/MBU")
    parser.add_argument("--bytes-per-param", type=float, default=2.0,
                        help="每个参数的字节数（BF16=2, FP8=1, FP4/NVFP4=0.5）。默认 2.0")
    parser.add_argument("--p50-threshold", type=float, default=6.5,
                        help="P50 Latency 阈值（秒）")
    parser.add_argument("--cooldown", type=int, default=15,
                        help="每轮测试间的冷却时间（秒）")
    parser.add_argument("--output-dir", type=str, default="qps_search_results",
                        help="结果输出根目录（实际存放到 <output-dir>/<model-name>/ 下）")
    parser.add_argument("--eval-last-n", type=int, default=2,
                        help="只用最后 N 轮来判定是否通过（默认 2）")
    parser.add_argument("--early-stop", action="store_true",
                        help="连续 2 次失败后提前停止")
    parser.add_argument("--search-mode", type=str, choices=["linear", "binary", "hybrid"],
                        default="linear",
                        help="搜索策略: linear=线性遍历, binary=二分搜索, hybrid=粗二分+细线性 (默认 linear)")

    qps_group = parser.add_mutually_exclusive_group(required=True)
    qps_group.add_argument("--qps-list", type=float, nargs="+",
                           help="要测试的 QPS 列表，如 4 5 6 7 8 10 12 (仅 linear 模式)")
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

    # 自动检测模型参数信息
    user_specified_bpp = args.bytes_per_param != 2.0
    if args.num_active_params is None or not user_specified_bpp:
        try:
            # 复用 online_replay.py 中的检测函数
            script_dir = os.path.dirname(os.path.abspath(args.script))
            sys.path.insert(0, script_dir)
            from online_replay import auto_detect_model_params
            print(f"正在从 HuggingFace 自动检测模型参数信息 ({args.model}) ...")
            detected_params, detected_bpp = auto_detect_model_params(args.model)
            if args.num_active_params is None and detected_params is not None:
                args.num_active_params = round(detected_params, 2)
                print(f"  激活参数量: {args.num_active_params}B (自动检测)")
            if not user_specified_bpp and detected_bpp is not None:
                args.bytes_per_param = detected_bpp
                print(f"  每参数字节数: {args.bytes_per_param} (自动检测)")
            if args.num_active_params is None:
                print("  未能检测激活参数量，MFU/MBU 将不会计算")
        except Exception as e:
            print(f"  自动检测失败: {e}")

    search_mode = args.search_mode
    if args.qps_list and search_mode != "linear":
        print(f"[WARN] --qps-list 仅支持 linear 模式，已自动切换为 linear")
        search_mode = "linear"

    print(f"\n自动 QPS 压力测试")
    print(f"  模型: {args.model}")
    print(f"  API: {args.api_base}")
    print(f"  日志: {args.input}")
    print(f"  P50 阈值: {args.p50_threshold}s")
    print(f"  Round Duration: {args.round_duration}s")
    print(f"  搜索模式: {search_mode}")
    if search_mode == "linear":
        print(f"  待测 QPS: {qps_values}")
    else:
        print(f"  QPS 范围: [{args.qps_start}, {args.qps_end}], 步长: {args.qps_step}")
    print(f"  冷却时间: {args.cooldown}s")
    print(f"  评估最后: {args.eval_last_n} 轮")
    if search_mode == "linear":
        print(f"  Early Stop: {args.early_stop}")
    if args.num_active_params is not None:
        print(f"  激活参数量: {args.num_active_params}B | 每参数字节数: {args.bytes_per_param}")
    print()

    if search_mode == "binary":
        all_results = search_binary(args)
    elif search_mode == "hybrid":
        all_results = search_hybrid(args)
    else:
        all_results = search_linear(qps_values, args)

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
