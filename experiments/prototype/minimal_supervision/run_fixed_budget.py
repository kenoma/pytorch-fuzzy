"""Fixed-label-budget evaluation on canonical freeze checkpoints.

The membership classifier, ridge control and random-label control use the same
budget. No model is retrained and no graph community discovery is required.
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
SLOP_DIR = os.path.abspath(os.path.join(HERE, "..", "slop"))
sys.path.insert(0, HERE)
sys.path.append(SLOP_DIR)

from minimal_supervision import (  # noqa: E402
    DATASETS, aggregate_fixed_budget_results, config_path,
    evaluate_fixed_budget_seed, output_path)
from run_champion_freeze import GPU_QUERY  # noqa: E402
from run_label_free_study import write_json_atomic  # noqa: E402
from run_minimal_supervision import active_family, update_list  # noqa: E402


def write_report(aggregate, path):
    lines = [
        "# Fixed-label-budget experiments", "",
        "Canonical freeze checkpoints; no retraining. Values are mean ± sample "
        "standard deviation across seeds. All classifiers at a given budget use "
        "the same number of labeled training images.", "",
        "The membership classifier and ridge control use the same label-free "
        "term representatives. The random control uses a nested random permutation.", "",
        "| Dataset | Budget | FPN ACC | Ridge ACC | Random ridge ACC | Covered ACC | Coverage | FPN classes | Random classes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, entry in aggregate["datasets"].items():
        for budget, row in entry["budgets"].items():
            if row.get("status") == "error":
                lines.append(f"| {dataset} | {budget} | error | — | — | — | — | — | — |")
                continue
            metrics = row["metrics"]
            def value(name):
                item = metrics[name]
                return f"{item['mean']:.4f} ± {item['std']:.4f}"
            lines.append(
                f"| {dataset} | {budget} | {value('classifier_accuracy')} | "
                f"{value('baseline_accuracy')} | {value('random_baseline_accuracy')} | "
                f"{value('classifier_covered_accuracy')} | {value('coverage')} | "
                f"{value('n_labeled_classes')} | {value('random_n_labeled_classes')} |")
    lines.extend(["", "## Errors", ""])
    errors = []
    for dataset, entry in aggregate["datasets"].items():
        for budget, row in entry["budgets"].items():
            if row.get("status") == "error":
                errors.append(f"- {dataset}/budget {budget}: {row.get('errors')}")
    lines.extend(errors or ["No protocol errors."])
    lines.extend(["", f"Aggregated JSON: `{os.path.basename(aggregate.get('output', ''))}`", ""])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("all",) + DATASETS, default="all")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--budgets", default="10,20,32",
                        help="common budgets; each must not exceed the term count")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--output-prefix", default="fixedbudget")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    budgets = tuple(int(value) for value in args.budgets.split(",") if value.strip())
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        parser.error("--seeds must contain unique non-negative integers")
    if not budgets or len(set(budgets)) != len(budgets) or any(
            budget < 1 for budget in budgets):
        parser.error("--budgets must contain unique positive integers")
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
                print(f"--- {dataset}/{family}: seed={seed}; budgets={budgets}", flush=True)
                if args.dry_run:
                    print(f"  config: {config_path(dataset, seed)}")
                    print(f"  output: {path}")
                    continue
                if os.path.exists(path) and not args.overwrite:
                    print(f"  skipped existing result: {path}", flush=True)
                    with open(path, encoding="utf-8") as handle:
                        result = json.load(handle)
                else:
                    result = evaluate_fixed_budget_seed(
                        dataset, family, seed, device,
                        output_prefix=args.output_prefix, budgets=budgets,
                        batch_size=args.batch_size)
                update_list(runs_path, {
                    "dataset": dataset, "family": family, "seed": seed,
                    "tag": result["tag"], "config": result["config"],
                    "checkpoint": result["checkpoint"], "output": path,
                    "budgets": list(budgets),
                }, ("dataset", "seed"))
            if args.dry_run:
                continue
            rows = []
            for path in paths:
                with open(path, encoding="utf-8") as handle:
                    rows.append(json.load(handle))
            aggregate_path = os.path.join(
                HERE, f"{args.output_prefix}_{dataset}_aggregated.json")
            aggregate = aggregate_fixed_budget_results(rows, aggregate_path)
            aggregate["output"] = aggregate_path
            write_json_atomic(aggregate_path, aggregate)
            report_path = os.path.join(
                HERE, f"{args.output_prefix}_{dataset}_report.md")
            write_report(aggregate, report_path)
            update_list(report_manifest_path, {
                "dataset": dataset, "family": family, "seeds": seeds,
                "budgets": list(budgets), "evaluation_output": aggregate_path,
                "report": report_path,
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
                             f"budgets={args.budgets} finished={datetime.now().isoformat()}\n")
                for item in samples:
                    handle.write(f"{item['time']} {item['stats']}\n")
    if args.dry_run:
        print(f"dry-run datasets: {','.join(datasets)}; seeds: {args.seeds}; budgets: {args.budgets}")
    else:
        print(f"saved runs manifest: {runs_path}")
        print(f"saved GPU log: {gpu_log}")


if __name__ == "__main__":
    main()
