"""Run minimal-supervision readout experiments on canonical freeze checkpoints.

No model is retrained by this script. Each dataset/seed job is evaluated
sequentially and writes a separate minsup_* JSON artifact.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
from datetime import datetime

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.abspath(os.path.join(HERE, ".."))
SLOP_DIR = os.path.abspath(os.path.join(HERE, "..", "slop"))
PYTHON = os.environ.get("FPN_PYTHON", r"F:\Python38\python.exe")
sys.path.insert(0, HERE)
sys.path.append(SLOP_DIR)

from minimal_supervision import (  # noqa: E402
    DATASETS, aggregate_results, config_path, evaluate_seed, output_path)
from run_champion_freeze import GPU_QUERY  # noqa: E402
from run_label_free_study import write_json_atomic  # noqa: E402


def active_family(dataset):
    with open(os.path.join(SLOP_DIR, "champions.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    return next(iter(manifest[dataset]))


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
    """Write a compact human-readable report from aggregated JSON."""
    lines = [
        "# Minimal-supervision experiments", "",
        "Canonical freeze checkpoints; no retraining in this pipeline. "
        "Values are mean ± sample standard deviation across seeds.", "",
        "Representative images are selected without labels. Ground-truth labels "
        "of those images simulate human labels; test labels are used only for final scoring.", "",
        "| Dataset | Protocol | Seeds | Labeled | Classifier ACC | Covered ACC | Ridge ACC | Clustering ACC | Purity |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, entry in aggregate["datasets"].items():
        for protocol in ("term", "graph_auto", "graph_prior"):
            row = entry["protocols"][protocol]
            if row.get("status") == "error":
                lines.append(f"| {dataset} | {protocol} | {entry['n_seeds']} | — | error | — | — | — | — |")
                continue
            metrics = row["metrics"]
            def value(name):
                item = metrics.get(name)
                if item is None:
                    return "—"
                return f"{item['mean']:.4f} ± {item['std']:.4f}"
            lines.append(
                f"| {dataset} | {protocol} | {entry['n_seeds']} | "
                f"{value('n_labeled')} | {value('classifier_accuracy')} | "
                f"{value('classifier_covered_accuracy')} | {value('baseline_accuracy')} | "
                f"{value('clustering_acc') if protocol != 'term' else '—'} | "
                f"{value('clustering_purity') if protocol != 'term' else '—'} |")
    lines.extend(["", "## Errors", ""])
    found = False
    for dataset, entry in aggregate["datasets"].items():
        for protocol, row in entry["protocols"].items():
            if row.get("status") == "error":
                found = True
                lines.append(f"- {dataset}/{protocol}: {row.get('errors')}")
    if not found:
        lines.append("No protocol errors.")
    lines.extend(["", "## Artifacts", "",
                  f"- Aggregated JSON: `{os.path.basename(aggregate.get('output', 'minsup_aggregated.json'))}`", ""])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("all",) + DATASETS, default="all")
    parser.add_argument("--seeds", default="0",
                        help="comma-separated seeds; new pilots default to seed 0")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--output-prefix", default="minsup")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--gallery", action="store_true",
                        help="save a seed-0 prototype/community montage")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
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
            family = active_family(dataset)
            paths = []
            for seed in seeds:
                path = output_path(args.output_prefix, dataset, seed)
                paths.append(path)
                print(f"--- {dataset}/{family}: seed={seed}", flush=True)
                if args.dry_run:
                    print(f"  config: {config_path(dataset, seed)}")
                    print(f"  output: {path}")
                    continue
                if os.path.exists(path) and not args.overwrite:
                    print(f"  skipped existing result: {path}", flush=True)
                    with open(path, encoding="utf-8") as handle:
                        result = json.load(handle)
                else:
                    result = evaluate_seed(
                        dataset, family, seed, device,
                        output_prefix=args.output_prefix,
                        make_gallery=bool(args.gallery and seed == 0),
                        batch_size=args.batch_size)
                update_list(runs_path, {
                    "dataset": dataset, "family": family, "seed": seed,
                    "tag": result["tag"], "config": result["config"],
                    "checkpoint": result["checkpoint"], "output": path,
                    "gallery": result.get("gallery"),
                }, ("dataset", "seed"))
            if args.dry_run:
                continue
            aggregate_path = os.path.join(
                HERE, f"{args.output_prefix}_{dataset}_aggregated.json")
            rows = []
            for path in paths:
                with open(path, encoding="utf-8") as handle:
                    rows.append(json.load(handle))
            aggregate = aggregate_results(rows, aggregate_path)
            aggregate["output"] = aggregate_path
            # Persist the output field without changing the aggregation schema.
            write_json_atomic(aggregate_path, aggregate)
            report_path = os.path.join(
                HERE, f"{args.output_prefix}_{dataset}_report.md")
            write_report(aggregate, report_path)
            update_list(report_manifest_path, {
                "dataset": dataset, "family": family, "seeds": seeds,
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
                handle.write(f"# datasets={','.join(datasets)} seeds={args.seeds} "
                             f"finished={datetime.now().isoformat()}\n")
                for item in samples:
                    handle.write(f"{item['time']} {item['stats']}\n")
    if args.dry_run:
        print(f"dry-run datasets: {','.join(datasets)}; seeds: {args.seeds}")
    else:
        print(f"saved runs manifest: {runs_path}")
        print(f"saved GPU log: {gpu_log}")


if __name__ == "__main__":
    main()
