"""Run canonical freeze configurations for additional seeds.

The active champion manifest is read only. Seed-0 checkpoints, configs and
 evaluation artifacts are preserved; new runs use distinct output prefixes.
Final evaluation aggregates seeds 0 through the requested seed set.
"""
import argparse
import copy
import json
import os
import statistics
import subprocess
import sys
import threading
from datetime import datetime

# Use the canonical slop directory for configurations and generated artifacts.
# This script is a reproducible entry point; it does not duplicate the pipeline.
HERE = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "slop"))
PROTO = os.path.abspath(os.path.join(HERE, ".."))
PYTHON = os.environ.get("FPN_PYTHON", r"F:\Python38\python.exe")
sys.path.insert(0, HERE)

from run_champion_freeze import GPU_QUERY, SPECS  # noqa: E402
from run_label_free_study import (  # noqa: E402
    command_for, write_config, write_json_atomic)

DATASETS = tuple(SPECS)
DEFAULT_SEEDS = tuple(range(1, 10))


def load_active_args(dataset):
    """Return family and canonical arguments from the active manifest."""
    path = os.path.join(HERE, "champions.json")
    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    family = SPECS[dataset]["family"]
    args = copy.deepcopy(manifest[dataset][family]["args"])
    args.pop("outdir", None)
    return family, args


def seed_tag(dataset, seed):
    return f"freeze_{dataset}_s{seed}"


def make_task_args(base_args, seed):
    args = copy.deepcopy(base_args)
    args.pop("outdir", None)
    args["seed"] = int(seed)
    return args


def config_path(dataset, seed):
    return os.path.join(HERE, f"champions_freeze_{dataset}_s{seed}.json")


def evaluation_path(dataset, output_prefix, seed):
    name = f"champions_freeze_{dataset}_s{seed}.json"
    return os.path.join(
        HERE, name.replace("champions_", f"{output_prefix}_eval_"))


def run_training_task(dataset, family, base_args, seed, dry_run):
    tag = seed_tag(dataset, seed)
    args = make_task_args(base_args, seed)
    command = command_for(dataset, tag, args)
    code = os.path.join(PROTO, f"pnf_hyp_{dataset}")
    checkpoint = os.path.join(code, "runs", tag, "ckpt.pt")
    expected_config = config_path(dataset, seed)
    if dry_run:
        config = expected_config
        created = False
    else:
        config, created = write_config(
            dataset, f"champions_freeze_{dataset}", seed, tag, args)
    task = {
        "dataset": dataset, "family": family, "seed": int(seed), "tag": tag,
        "checkpoint": checkpoint, "config": config, "command": command,
    }
    print(f"--- {dataset}: seed={seed} ({tag})", flush=True)
    print(f"  config: {config} (created={created})", flush=True)
    print("  command: " + " ".join(command), flush=True)
    if dry_run:
        task["dry_run"] = True
        return task
    if not os.path.exists(checkpoint):
        subprocess.run(command, cwd=code, check=True)
    else:
        print(f"  skipped training: checkpoint exists: {checkpoint}", flush=True)
    return task


def update_json_list(path, task, key_fields):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            rows = json.load(handle)
    key = tuple(task.get(field) for field in key_fields)
    rows = [row for row in rows
            if tuple(row.get(field) for field in key_fields) != key]
    rows.append(task)
    write_json_atomic(path, rows)


def aggregate_activations(paths, output_path, dataset):
    """Aggregate seed-level activation statistics with sample SD."""
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            rows.append(json.load(handle))
    if not rows:
        raise ValueError("at least one activation file is required")
    result = {key: value for key, value in rows[0].items()
              if key not in {"splits", "seed", "tag", "config", "device"}}
    result.update({
        "tag": seed_tag(dataset, 0), "seed": "0-9",
        "n_seeds": len(rows),
        "aggregation": "mean and sample standard deviation across seeds",
    })
    result["splits"] = {}
    for split in ("train", "test"):
        seed_rows = [row["splits"][split] for row in rows]
        mean_values = [float(row["mean"]) for row in seed_rows]
        zero_values = [float(row["zero_fraction"]) for row in seed_rows]
        gt2_values = [float(row["fraction_gt_2"]) for row in seed_rows]
        gt3_values = [float(row["fraction_gt_3"]) for row in seed_rows]
        histogram = {}
        for row in seed_rows:
            for count, value in row["histogram"]:
                histogram[count] = histogram.get(count, 0) + value
        result["splits"][split] = {
            "n": sum(int(row["n"]) for row in seed_rows),
            "n_terms": int(seed_rows[0]["n_terms"]),
            "mean": statistics.mean(mean_values),
            "std_ddof0": (statistics.stdev(mean_values)
                          if len(mean_values) > 1 else 0.0),
            "median": statistics.mean(
                float(row["median"]) for row in seed_rows),
            "min": min(int(row["min"]) for row in seed_rows),
            "max": max(int(row["max"]) for row in seed_rows),
            "zero_fraction": statistics.mean(zero_values),
            "fraction_gt_2": statistics.mean(gt2_values),
            "fraction_gt_3": statistics.mean(gt3_values),
            "histogram": [[count, histogram[count]]
                          for count in sorted(histogram)],
            "seed_values": {
                "mean": mean_values,
                "zero_fraction": zero_values,
                "fraction_gt_2": gt2_values,
                "fraction_gt_3": gt3_values,
            },
        }
    write_json_atomic(output_path, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("all",) + DATASETS, default="all")
    parser.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9",
                        help="new seeds to train; seed 0 is added for final evaluation")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        parser.error("--seeds must contain unique non-negative integers")

    runs_path = os.path.join(HERE, "freeze_multiseed_runs.json")
    report_manifest_path = os.path.join(
        HERE, "freeze_multiseed_report_manifest.json")
    gpu_log = os.path.join(HERE, "freeze_multiseed_gpu.log")
    gpu_samples = []
    stop_monitor = threading.Event()

    def sample_gpu():
        try:
            stats = subprocess.check_output(GPU_QUERY, text=True).strip()
        except Exception as exc:  # pragma: no cover - diagnostic only
            stats = f"ERROR: {exc!r}"
        gpu_samples.append({"time": datetime.now().isoformat(), "stats": stats})

    def monitor():
        while not stop_monitor.is_set():
            sample_gpu()
            stop_monitor.wait(30)

    monitor_thread = None
    if not args.dry_run:
        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()
    try:
        for dataset in datasets:
            family, base_args = load_active_args(dataset)
            tasks = []
            for seed in seeds:
                task = run_training_task(
                    dataset, family, base_args, seed, args.dry_run)
                tasks.append(task)
                if not args.dry_run:
                    update_json_list(
                        runs_path, task, ("dataset", "tag"))
            if args.dry_run:
                continue

            # Seed 0 is already present in the canonical freeze set. Create it
            # only if an older/incomplete checkout lacks one of its artifacts.
            seed0_checkpoint = os.path.join(
                PROTO, f"pnf_hyp_{dataset}", "runs", seed_tag(dataset, 0),
                "ckpt.pt")
            seed0_config = config_path(dataset, 0)
            if not os.path.exists(seed0_checkpoint) or not os.path.exists(seed0_config):
                seed0_task = run_training_task(
                    dataset, family, base_args, 0, False)
                update_json_list(
                    runs_path, seed0_task, ("dataset", "tag"))

            eval_seeds = sorted(set([0] + seeds))
            output_prefix = f"freeze_multiseed_{dataset}"
            eval_command = [
                PYTHON, "-u", os.path.join(HERE, "evaluate_label_free.py"),
                "--config-prefix", f"champions_freeze_{dataset}",
                "--output-prefix", output_prefix,
                "--dataset", dataset, "--family", family,
                "--seeds", ",".join(str(seed) for seed in eval_seeds),
                "--graph-stability",
            ]
            print("  evaluating seeds " + ",".join(
                str(seed) for seed in eval_seeds), flush=True)
            print("  " + " ".join(eval_command), flush=True)
            subprocess.run(eval_command, cwd=HERE, check=True)

            activation_paths = []
            for seed in eval_seeds:
                activation_path = os.path.join(
                    HERE, f"{output_prefix}_activations_s{seed}.json")
                activation_command = [
                    PYTHON, "-u",
                    os.path.join(HERE, "evaluate_sparse_activations.py"),
                    "--config", config_path(dataset, seed),
                    "--output", activation_path,
                    "--dataset", dataset, "--family", family,
                ]
                subprocess.run(activation_command, cwd=HERE, check=True)
                activation_paths.append(activation_path)

            aggregated_eval = os.path.join(
                HERE, f"{output_prefix}_aggregated.json")
            aggregated_activation = os.path.join(
                HERE, f"{output_prefix}_activations_aggregated.json")
            aggregate_activations(
                activation_paths, aggregated_activation, dataset)
            update_json_list(report_manifest_path, {
                "dataset": dataset, "family": family,
                "tag": seed_tag(dataset, 0), "seeds": eval_seeds,
                "evaluation_output": aggregated_eval,
                "activation_output": aggregated_activation,
            }, ("dataset", "tag"))
            print(f"saved aggregated: {aggregated_eval}", flush=True)
            print(f"saved aggregated activations: {aggregated_activation}",
                  flush=True)
    finally:
        if monitor_thread is not None:
            stop_monitor.set()
            monitor_thread.join()
            sample_gpu()
            with open(gpu_log, "a", encoding="utf-8") as handle:
                handle.write(f"# datasets={','.join(datasets)} "
                             f"seeds={args.seeds} "
                             f"finished={datetime.now().isoformat()}\n")
                for sample in gpu_samples:
                    handle.write(f"{sample['time']} {sample['stats']}\n")
    if args.dry_run:
        print(f"dry-run datasets: {','.join(datasets)}; seeds: {args.seeds}")
    else:
        print(f"saved runs manifest: {runs_path}")
        print(f"saved report manifest: {report_manifest_path}")
        print(f"saved GPU log: {gpu_log}")


if __name__ == "__main__":
    main()
