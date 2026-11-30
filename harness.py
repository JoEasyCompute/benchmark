#!/usr/bin/env python3
import csv
import json
import math
import os
import statistics

os.makedirs("results", exist_ok=True)
jsonl_path = "results/metrics.jsonl"
csv_path = "results/metrics.csv"
summary_json_path = "results/metrics_summary.json"
summary_csv_path = "results/metrics_summary.csv"

SUMMARY_METRIC_KEYS = {
    "steps_per_sec",
    "tokens_per_sec",
    "time_s",
    "end_to_end_time_s",
    "reqs_per_s",
    "generated_tokens",
    "gen_tokens_per_s",
    "hashrate_hs", "hashes_per_joule", "accepted_shares", "rejected_shares",
    "mean_power_w",
    "gen_tokens_per_watt",
    "energy_j",
    "latency_ms_mean",
    "latency_ms_p50",
    "latency_ms_p95",
    "ttft_ms_mean",
    "throughput",
    "generated_tokens_per_s", "tflops", "bandwidth_gbps", "tokens_per_joule", "images_per_joule",
    "memory_peak_bytes", "peak_memory_bytes", "final_loss", "render_time_s", "startup_load_time_s",
    "power_sample_count", "power_coverage", "power_started_s", "power_ended_s",
    "drain_s", "requests_without_token_usage", "observed_output_tokens_min", "observed_output_tokens_max",
    "queue_s", "inter_token_latency_ms", "errors",
    "images_total",
    "measured_iterations",
    "overflow_retries",
    "images_per_sec",
    "load_seconds",
    "mean_s_per_iter",
    "warm",
    "cold",
    "compile",
    "requests",
    "latency_samples",
    "batch_latency_ms_mean",
    "batch_latency_ms_p50",
    "batch_latency_ms_p95",
    "vram_max_gpu_peak_mib", "vram_sample_count",
    "batch_latency_per_item_proxy_ms_mean",
    "batch_latency_per_item_proxy_ms_p50",
    "batch_latency_per_item_proxy_ms_p95",
    # Power-limit telemetry (see benchmarks/energy.py).
    "power_limit_w", "power_cap_utilization", "sm_clock_mhz_mean", "gpu_temp_c_max",
    "sw_power_cap_fraction", "thermal_throttle_fraction", "hw_slowdown_fraction",
    "telemetry_sample_count", "power_window_skew_s",
    # Sustained Blender rendering.
    "frames_per_min", "frames_rendered", "warmup_render_s", "late_start_s", "measured_window_s",
}
# Varying per repeat; summarised separately so they never split a workload group.
PER_REPEAT_KEYS = {
    "repeat_index", "repeat_count", "power_sampler_available", "power_unavailable_reason",
    "per_gpu_hashrate_hs", "vram_peak_mib_by_gpu", "power_bound", "power_limit_per_gpu_w",
}
SUMMARY_METRIC_KEYS.update(
    f'{prefix}_{stat}' for prefix in ('latency_ms', 'ttft_ms', 'stream_chunk_gap_ms',
                                      'inter_token_latency_ms', 'queue_ms')
    for stat in ('mean', 'p50', 'p95', 'p99')
)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def write_csv(path, rows):
    if not rows:
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def summarize_rows(rows):
    groups = {}
    for row in rows:
        group_key = tuple(
            sorted(
                (k, json.dumps(v, sort_keys=True))
                for k, v in row.items()
                if k not in SUMMARY_METRIC_KEYS and k not in PER_REPEAT_KEYS
            )
        )
        groups.setdefault(group_key, []).append(row)

    summaries = []
    for key, group_rows in groups.items():
        summary = {k: json.loads(v) for k, v in key}
        repeat_values = sorted(
            {int(r["repeat_index"]) for r in group_rows if is_number(r.get("repeat_index"))}
        )
        summary["summary_count"] = len(group_rows)
        if any('power_sampler_available' in row for row in group_rows):
            summary['power_sampler_available'] = all(row.get('power_sampler_available', False) for row in group_rows)
        bound = [row["power_bound"] for row in group_rows if isinstance(row.get("power_bound"), bool)]
        if bound:
            summary["power_bound_fraction"] = round(sum(bound) / len(bound), 6)
            summary["power_bound"] = sum(bound) * 2 > len(bound)
        limits = [row["power_limit_per_gpu_w"] for row in group_rows if row.get("power_limit_per_gpu_w")]
        if limits:
            summary["power_limit_per_gpu_w"] = limits[-1]
        if repeat_values:
            summary["repeat_indices"] = ",".join(map(str, repeat_values))

        for metric_key in sorted(SUMMARY_METRIC_KEYS):
            values = [float(r[metric_key]) for r in group_rows if is_number(r.get(metric_key))]
            if not values:
                continue
            summary[f"{metric_key}_mean"] = round(statistics.fmean(values), 6)
            summary[f"{metric_key}_count"] = len(values)
            summary[f"{metric_key}_median"] = round(statistics.median(values), 6)
            summary[f"{metric_key}_min"] = round(min(values), 6)
            summary[f"{metric_key}_max"] = round(max(values), 6)
            summary[f"{metric_key}_stdev"] = round(statistics.stdev(values), 6) if len(values) > 1 else 0.0

        summaries.append(summary)

    return summaries


rows = []
if os.path.exists(jsonl_path):
    with open(jsonl_path, "r") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

if rows:
    write_csv(csv_path, rows)
    summaries = summarize_rows(rows)
    with open(summary_json_path, "w") as f:
        json.dump(summaries, f, indent=2)
        f.write("\n")
    write_csv(summary_csv_path, summaries)
    print(f"Wrote {csv_path} with {len(rows)} rows")
    print(f"Wrote {summary_csv_path} with {len(summaries)} summary rows")
else:
    print("No metrics found to consolidate.")
