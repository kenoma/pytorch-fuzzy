"""Run architecture-matched baseline tasks sequentially."""
import argparse
import json
import os
import subprocess
import sys
import threading
from datetime import datetime

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SLOP_DIR = os.path.abspath(os.path.join(HERE, "..", "slop"))
PYTHON = os.environ.get("FPN_PYTHON", r"F:\Python38\python.exe")
sys.path.insert(0, HERE)
sys.path.append(SLOP_DIR)

from baselines import (  # noqa: E402
    DATASETS, METHODS, aggregate_baseline_results, output_path)
from run_champion_freeze import GPU_QUERY  # noqa: E402
from run_label_free_study import write_json_atomic  # noqa: E402

WORKER = os.path.join(HERE, "baseline_worker.py")


def update_list(path, row, key_fields):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            rows = json.load(handle)
    key = tuple(row.get(field) for field in key_fields)
    rows = [old for old in rows
            if tuple(old.get(field) for field in key_fields) != key]
    rows.append(row)
    write_json_atomic(path, rows)


def write_report(aggregate, path):
    lines = [
        "# Architecture-matched baseline results", "",
        "Values are mean ± sample standard deviation across seeds.", "",
        "| Method | Parameters | Clusters | ACC | Purity | NMI | ARI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, entry in aggregate["datasets"].items():
        lines.extend(["", f"## {dataset}", ""])
        for method, row in entry["methods"].items():
            metrics = row["metrics"]
            def value(name):
                if name not in metrics:
                    return "—"
                item = metrics[name]
                return f"{item['mean']:.4f} ± {item['std']:.4f}"
            params = metrics.get("total_params")
            param_text = (f"{params['mean']:.0f}" if params else "—")
            lines.append(
                f"| {method} | {param_text} | {value('n_clusters')} | "
                f"{value('acc')} | {value('purity')} | {value('nmi')} | "
                f"{value('ari')} |")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("all",) + DATASETS, default="all")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--output-prefix", default="baselines")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=None,
                        help="optional reconstruction-epoch override for smoke tests")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    methods = [value for value in args.methods.split(",") if value]
    if not methods or any(method not in METHODS for method in methods):
        parser.error("invalid --methods")
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        parser.error("--seeds must contain unique non-negative integers")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runs_path = os.path.join(HERE, f"{args.output_prefix}_runs.json")
    report_manifest_path = os.path.join(
        HERE, f"{args.output_prefix}_report_manifest.json")
    gpu_log = os.path.join(HERE, f"{args.output_prefix}_gpu.log")
    samples, stop = [], threading.Event()

    def sample_gpu():
        try:
            stats = subprocess.check_output(GPU_QUERY, text=True).strip()
        except Exception as exc:
            stats = f"ERROR: {exc!r}"
        samples.append({"time": datetime.now().isoformat(), "stats": stats})

    def monitor():
        while not stop.is_set():
            sample_gpu()
            stop.wait(30)

    thread = None
    if not args.dry_run:
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
    try:
        for dataset in datasets:
            paths = []
            for method in methods:
                for seed in seeds:
                    path = output_path(args.output_prefix, method, dataset, seed)
                    paths.append(path)
                    print(f"--- {dataset}/{method}: seed={seed}", flush=True)
                    if args.dry_run:
                        print(f"  output: {path}")
                        continue
                    result = None
                    if os.path.exists(path) and not args.overwrite:
                        with open(path, encoding="utf-8") as handle:
                            candidate = json.load(handle)
                        if all(field in candidate for field in
                               ("tag", "config", "checkpoint")):
                            result = candidate
                            print(f"  skipped existing result: {path}", flush=True)
                        else:
                            print(f"  ignoring invalid result: {path}", flush=True)
                    if result is None:
                        command = [
                            PYTHON, "-u", WORKER, "--dataset", dataset,
                            "--method", method, "--seed", str(seed),
                            "--device", device, "--output-prefix", args.output_prefix,
                            "--batch-size", str(args.batch_size),
                        ]
                        if args.epochs is not None and method in ("ae_kmeans", "vq_vae", "swav"):
                            command.extend(["--epochs", str(args.epochs)])
                        subprocess.run(command, cwd=HERE, check=True)
                        with open(path, encoding="utf-8") as handle:
                            result = json.load(handle)
                    update_list(runs_path, {
                        "dataset": dataset, "method": method, "seed": seed,
                        "tag": result["tag"], "config": result["config"],
                        "checkpoint": result["checkpoint"], "output": path,
                        "total_params": result.get("total_params"),
                        "fpn_total_params": result.get("fpn_total_params"),
                    }, ("dataset", "method", "seed"))
            if args.dry_run:
                continue
            rows = []
            for path in paths:
                with open(path, encoding="utf-8") as handle:
                    rows.append(json.load(handle))
            aggregate_path = os.path.join(
                HERE, f"{args.output_prefix}_{dataset}_aggregated.json")
            aggregate = aggregate_baseline_results(rows, aggregate_path)
            aggregate["output"] = aggregate_path
            write_json_atomic(aggregate_path, aggregate)
            report_path = os.path.join(
                HERE, f"{args.output_prefix}_{dataset}_report.md")
            write_report(aggregate, report_path)
            update_list(report_manifest_path, {
                "dataset": dataset, "methods": methods, "seeds": seeds,
                "evaluation_output": aggregate_path, "report": report_path,
            }, ("dataset",))
            print(f"saved aggregated: {aggregate_path}", flush=True)
            print(f"saved report: {report_path}", flush=True)
    finally:
        if thread is not None:
            stop.set()
            thread.join()
            sample_gpu()
            with open(gpu_log, "a", encoding="utf-8") as handle:
                handle.write(f"# datasets={','.join(datasets)} "
                             f"methods={args.methods} seeds={args.seeds} "
                             f"finished={datetime.now().isoformat()}\n")
                for item in samples:
                    handle.write(f"{item['time']} {item['stats']}\n")
    if args.dry_run:
        print(f"dry-run datasets: {','.join(datasets)}; methods: {args.methods}; "
              f"seeds: {args.seeds}")
    else:
        print(f"saved runs manifest: {runs_path}")
        print(f"saved GPU log: {gpu_log}")


if __name__ == "__main__":
    main()
