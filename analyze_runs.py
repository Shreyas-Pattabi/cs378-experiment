import argparse
import os
import re
from pathlib import Path

import pandas as pd


GPU_POWER_RE = re.compile(r"GPU Power:\s+(\d+)\s+mW")
CPU_POWER_RE = re.compile(r"CPU Power:\s+(\d+)\s+mW")
COMBINED_POWER_RE = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s+(\d+)\s+mW")


def parse_metadata(path: Path) -> dict:
    meta = {}
    if not path.exists():
        return meta

    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    return meta


def parse_power_log(path: Path) -> dict:
    gpu_mw = []
    cpu_mw = []
    combined_mw = []

    if not path.exists():
        return {
            "num_power_samples": 0,
            "avg_gpu_power_mw": None,
            "avg_cpu_power_mw": None,
            "avg_combined_power_mw": None,
            "gpu_energy_j": None,
            "cpu_energy_j": None,
            "combined_energy_j": None,
        }

    with path.open("r", errors="ignore") as f:
        for line in f:
            m = GPU_POWER_RE.search(line)
            if m:
                gpu_mw.append(float(m.group(1)))
                continue

            m = CPU_POWER_RE.search(line)
            if m:
                cpu_mw.append(float(m.group(1)))
                continue

            m = COMBINED_POWER_RE.search(line)
            if m:
                combined_mw.append(float(m.group(1)))
                continue

    # powermetrics sampled at ~1 second intervals in your setup
    sample_interval_s = 1.0

    def avg(xs):
        return sum(xs) / len(xs) if xs else None

    def energy_j(xs):
        if not xs:
            return None
        # mW -> W = /1000, then * seconds
        return sum(x / 1000.0 * sample_interval_s for x in xs)

    return {
        "num_power_samples": max(len(gpu_mw), len(cpu_mw), len(combined_mw)),
        "avg_gpu_power_mw": avg(gpu_mw),
        "avg_cpu_power_mw": avg(cpu_mw),
        "avg_combined_power_mw": avg(combined_mw),
        "gpu_energy_j": energy_j(gpu_mw),
        "cpu_energy_j": energy_j(cpu_mw),
        "combined_energy_j": energy_j(combined_mw),
    }


def parse_request_log(path: Path, sla_ms: float) -> dict:
    if not path.exists():
        return {
            "num_requests": 0,
            "mean_latency_ms": None,
            "p50_latency_ms": None,
            "p95_latency_ms": None,
            "mean_queue_wait_ms": None,
            "p95_queue_wait_ms": None,
            "mean_batch_size": None,
            "max_batch_size_observed": None,
            "sla_ms": sla_ms,
            "sla_violation_rate": None,
        }

    df = pd.read_csv(path)

    if df.empty:
        return {
            "num_requests": 0,
            "mean_latency_ms": None,
            "p50_latency_ms": None,
            "p95_latency_ms": None,
            "mean_queue_wait_ms": None,
            "p95_queue_wait_ms": None,
            "mean_batch_size": None,
            "max_batch_size_observed": None,
            "sla_ms": sla_ms,
            "sla_violation_rate": None,
        }

    lat = df["latency_ms"]
    batch = df["batch_size"]

    queue_wait = df["queue_wait_ms"] if "queue_wait_ms" in df.columns else None

    result = {
        "num_requests": int(len(df)),
        "mean_latency_ms": float(lat.mean()),
        "p50_latency_ms": float(lat.quantile(0.50)),
        "p95_latency_ms": float(lat.quantile(0.95)),
        "mean_queue_wait_ms": float(queue_wait.mean()) if queue_wait is not None else None,
        "p95_queue_wait_ms": float(queue_wait.quantile(0.95)) if queue_wait is not None else None,
        "mean_batch_size": float(batch.mean()),
        "max_batch_size_observed": int(batch.max()),
        "sla_ms": float(sla_ms),
        "sla_violation_rate": float((lat > sla_ms).mean()),
    }
    return result


def analyze_run(run_dir: Path, sla_ms: float) -> dict:
    metadata = parse_metadata(run_dir / "metadata.txt")
    power = parse_power_log(run_dir / "power_metrics.log")
    requests = parse_request_log(run_dir / "request_log.csv", sla_ms=sla_ms)

    row = {
        "run_name": run_dir.name,
        **metadata,
        **requests,
        **power,
    }

    # energy per request
    nreq = row.get("num_requests", 0) or 0
    row["gpu_energy_per_request_j"] = (
        row["gpu_energy_j"] / nreq if row.get("gpu_energy_j") is not None and nreq > 0 else None
    )
    row["cpu_energy_per_request_j"] = (
        row["cpu_energy_j"] / nreq if row.get("cpu_energy_j") is not None and nreq > 0 else None
    )
    row["combined_energy_per_request_j"] = (
        row["combined_energy_j"] / nreq if row.get("combined_energy_j") is not None and nreq > 0 else None
    )

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--sla-ms", type=float, default=500.0)
    parser.add_argument("--output", default="results_summary.csv")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    run_dirs = sorted([p for p in results_dir.iterdir() if p.is_dir()])

    rows = []
    for run_dir in run_dirs:
        try:
            row = analyze_run(run_dir, sla_ms=args.sla_ms)
            rows.append(row)
        except Exception as e:
            print(f"Skipping {run_dir}: {e}")

    if not rows:
        print("No run directories found.")
        return

    df = pd.DataFrame(rows)

    preferred_cols = [
        "run_name",
        "rate",
        "batch_size",
        "wait_ms",
        "duration",
        "num_requests",
        "mean_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "mean_queue_wait_ms",
        "p95_queue_wait_ms",
        "mean_batch_size",
        "max_batch_size_observed",
        "sla_ms",
        "sla_violation_rate",
        "avg_gpu_power_mw",
        "avg_cpu_power_mw",
        "avg_combined_power_mw",
        "gpu_energy_j",
        "cpu_energy_j",
        "combined_energy_j",
        "gpu_energy_per_request_j",
        "cpu_energy_per_request_j",
        "combined_energy_per_request_j",
        "num_power_samples",
    ]

    cols = [c for c in preferred_cols if c in df.columns] + [c for c in df.columns if c not in preferred_cols]
    df = df[cols]

    df.to_csv(args.output, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved summary to {args.output}")


if __name__ == "__main__":
    main()