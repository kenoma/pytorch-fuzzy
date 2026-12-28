"""Train and evaluate one architecture-matched baseline task."""
import argparse
import copy
import importlib
import json
import math
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.abspath(os.path.join(HERE, ".."))
SLOP_DIR = os.path.abspath(os.path.join(HERE, "..", "slop"))
PYTHON = os.environ.get("FPN_PYTHON", r"F:\Python38\python.exe")
sys.path.insert(0, HERE)
sys.path.append(SLOP_DIR)

import pfnb  # noqa: E402
from baselines import (  # noqa: E402
    count_parameters, evaluate_kmeans, evaluate_predictions, evaluate_vq,
    infer_encoder, load_dataset, make_baseline_model, output_path)
from minimal_supervision import infer_run, load_run  # noqa: E402
from run_label_free_study import command_for, write_json_atomic  # noqa: E402


def load_active(dataset):
    with open(os.path.join(SLOP_DIR, "champions.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    family = next(iter(manifest[dataset]))
    args = copy.deepcopy(manifest[dataset][family]["args"])
    args.pop("outdir", None)
    return family, args


def base_result(dataset, method, seed, output, tag, config, checkpoint,
                metadata, metrics):
    result = {
        "dataset": dataset, "method": method, "seed": int(seed), "tag": tag,
        "config": config, "checkpoint": checkpoint, "output": output,
    }
    result.update(metadata)
    result.update(metrics)
    return result


def finish_model(model, device):
    del model
    if device == "cuda":
        torch.cuda.empty_cache()


def run_fpn(dataset, family, seed, device, output_prefix, batch_size):
    mdl, config = load_run(dataset, family, seed, device)
    output = output_path(output_prefix, "fpn", dataset, seed)
    try:
        inferred = infer_run(mdl, batch_size)
        y_tr = mdl["ytr"].detach().cpu().numpy()
        y_te =mdl["yte"].detach().cpu().numpy()
        pred_tr = inferred["log_mu_tr"].argmax(axis=1)
        pred_te = inferred["log_mu_te"].argmax(axis=1)
        metrics = evaluate_predictions(pred_tr, pred_te, y_tr, y_te)
        metadata = {
            "total_params": count_parameters(mdl["model"]),
            "fpn_total_params": count_parameters(mdl["model"]),
            "parameter_difference": 0,
        }
        tag = f"freeze_{dataset}_s{seed}"
        checkpoint = os.path.join(PROTO, f"pnf_hyp_{dataset}", "runs", tag,
                                  "ckpt.pt")
        result = base_result(dataset, "fpn", seed, output, tag, config,
                             checkpoint, metadata, metrics)
        write_json_atomic(output, result)
        return result
    finally:
        del mdl
        if device == "cuda":
            torch.cuda.empty_cache()


def run_swav(dataset, family, seed, device, output_prefix, batch_size,
             epochs_override=None):
    args = load_active(dataset)[1]
    if epochs_override is not None:
        args["epochs"] = int(epochs_override)
    args["losses"] = ""
    args["seed"] = int(seed)
    tag = f"baseline_swav_{dataset}_s{seed}"
    code = os.path.join(PROTO, f"pnf_hyp_{dataset}")
    checkpoint = os.path.join(code, "runs", tag, "ckpt.pt")
    if not os.path.exists(checkpoint):
        command = command_for(dataset, tag, args)
        print("  SwAV command: " + " ".join(command), flush=True)
        subprocess.run(command, cwd=code, check=True)
    config = os.path.join(
        HERE, f"{output_prefix}_config_swav_{dataset}_s{seed}.json")
    write_json_atomic(config, {dataset: {family: {
        "tag": tag, "exp_dir": f"pnf_hyp_{dataset}", "args": args,
    }}})
    previous = pfnb.CHAMPIONS_JSON
    pfnb.CHAMPIONS_JSON = config
    try:
        mdl = pfnb.load(dataset, family, device)
    finally:
        pfnb.CHAMPIONS_JSON = previous
    output = output_path(output_prefix, "swav", dataset, seed)
    try:
        _, _, log_tr, log_te = pfnb.mus(mdl, return_log=True)
        y_tr = mdl["ytr"].detach().cpu().numpy()
        y_te =mdl["yte"].detach().cpu().numpy()
        metrics = evaluate_predictions(log_tr.argmax(axis=1),
                                       log_te.argmax(axis=1), y_tr, y_te)
        metadata = {
            "total_params": count_parameters(mdl["model"]),
            "fpn_total_params": count_parameters(mdl["model"]),
            "parameter_difference": 0,
        }
        result = base_result(dataset, "swav", seed, output, tag, config,
                             checkpoint, metadata, metrics)
        write_json_atomic(output, result)
        return result
    finally:
        del mdl
        if device == "cuda":
            torch.cuda.empty_cache()


def emb_norm_penalty(z):
    return (z.norm(dim=1) - 1.0).pow(2).mean()


def run_reconstruction(dataset, method, seed, device, output_prefix,
                       batch_size, epochs_override=None):
    family, args = load_active(dataset)
    if epochs_override is not None:
        args["epochs"] = int(epochs_override)
    common, ((x_tr, y_tr), (x_te, y_te)) = load_dataset(dataset, device)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model, metadata = make_baseline_model(dataset, args, method, device)
    n = x_tr.shape[0]
    bs = int(args["batch_size"])
    epochs = int(args["epochs"])
    warmup = int(args.get("warmup_epochs", 0))
    steps_per_epoch = math.ceil(n / bs)
    total_steps = epochs * steps_per_epoch

    encoder_params = list(model.encoder.parameters())
    head_params = list(model.decoder.parameters())
    if method == "vq_vae":
        head_params.append(model.codebook)
    opt = torch.optim.AdamW([
        {"params": encoder_params, "lr": args["lr_encoder"],
         "weight_decay": args.get("wd", 0.0)},
        {"params": head_params, "lr": args["lr_fuzzy"], "weight_decay": 0.0},
    ])

    def lr_cosine(step):
        warm_steps = warmup * steps_per_epoch
        if step < warm_steps:
            return step / max(1, warm_steps)
        progress = (step - warm_steps) / max(1, total_steps - warm_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_cosine)
    if dataset == "fashion":
        aug_loader = importlib.import_module("aug_loader")
        loader = aug_loader.make_loader(
            common.DATA_ROOT, bs, int(args.get("workers", 12)), int(seed),
            return_original=True)

        def batches():
            for xb, a, b in loader:
                yield (xb.to(device, non_blocking=True),
                       a.to(device, non_blocking=True),
                       b.to(device, non_blocking=True))
    else:
        def batches():
            perm = torch.randperm(n, device=device)
            for i in range(0, n, bs):
                xb = x_tr[perm[i:i + bs]]
                a = common.augment(
                    xb, args.get("aug_translate", 0.125),
                    args.get("aug_noise", 0.03), args.get("aug_rot", 0.0))
                b = common.augment(
                    xb, args.get("aug_translate", 0.125),
                    args.get("aug_noise", 0.03), args.get("aug_rot", 0.0))
                yield xb, a, b

    history = []
    for epoch in range(epochs):
        model.train()
        totals = {"loss": 0.0, "reconstruction": 0.0, "n": 0}
        for xb, a, b in batches():
            if method == "ae_kmeans":
                recon_a, z_a = model(a)
                recon_b, z_b = model(b)
                reconstruction = 0.5 * (
                    F.mse_loss(recon_a, xb) + F.mse_loss(recon_b, xb))
                loss = reconstruction
            else:
                recon_a, z_a, q_a, _ = model(a)
                recon_b, z_b, q_b, _ = model(b)
                reconstruction = 0.5 * (
                    F.mse_loss(recon_a, xb) + F.mse_loss(recon_b, xb))
                codebook = 0.5 * (
                    F.mse_loss(q_a, z_a.detach()) +
                    F.mse_loss(q_b, z_b.detach()))
                commitment = 0.5 * (
                    F.mse_loss(z_a, q_a.detach()) +
                    F.mse_loss(z_b, q_b.detach()))
                loss = reconstruction + codebook + 0.25 * commitment
            if epoch < warmup:
                warm = 0.5 * (emb_norm_penalty(z_a) + emb_norm_penalty(z_b))
                loss = loss + float(args.get("lambda_norm", 50.0)) * warm
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            scheduler.step()
            count = xb.shape[0]
            totals["loss"] += float(loss.detach()) * count
            totals["reconstruction"] += float(reconstruction.detach()) * count
            totals["n"] += count
        row = {"epoch": epoch,
               "loss": totals["loss"] / max(1, totals["n"]),
               "reconstruction": totals["reconstruction"] / max(1, totals["n"])}
        history.append(row)
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1 or epoch == warmup - 1:
            print(f"  {method} seed={seed} epoch={epoch} "
                  f"loss={row['loss']:.5f}", flush=True)

    tag = f"baseline_{method}_{dataset}_s{seed}"
    run_dir = os.path.join(PROTO, f"pnf_hyp_{dataset}", "runs", tag)
    os.makedirs(run_dir, exist_ok=True)
    checkpoint = os.path.join(run_dir, "ckpt.pt")
    torch.save({"args": args, "method": method, "model": model.state_dict(),
                "metadata": metadata}, checkpoint)
    history_path = os.path.join(run_dir, "history.json")
    write_json_atomic(history_path, history)
    config = os.path.join(
        HERE, f"{output_prefix}_config_{method}_{dataset}_s{seed}.json")
    write_json_atomic(config, {
        "dataset": dataset, "method": method, "seed": int(seed), "tag": tag,
        "args": args, "metadata": metadata, "checkpoint": checkpoint,
    })

    if method == "ae_kmeans":
        z_tr = infer_encoder(model.encoder, x_tr, batch_size)
        z_te = infer_encoder(model.encoder, x_te, batch_size)
        metrics = evaluate_kmeans(
            z_tr, z_te, y_tr.detach().cpu().numpy(), y_te.detach().cpu().numpy(),
            int(args["d_fuzzy"]), seed)
    else:
        metrics = evaluate_vq(
            model, x_tr, x_te, y_tr.detach().cpu().numpy(),
            y_te.detach().cpu().numpy(), batch_size)
    output = output_path(output_prefix, method, dataset, seed)
    result = base_result(dataset, method, seed, output, tag, config,
                         checkpoint, metadata, metrics)
    result["history"] = history_path
    write_json_atomic(output, result)
    finish_model(model, device)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("mnist", "usps", "fashion"))
    parser.add_argument("--method", required=True,
                        choices=("fpn", "ae_kmeans", "vq_vae", "swav"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--output-prefix", default="baselines")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    family, _ = load_active(args.dataset)
    print(f"--- {args.dataset}/{args.method}: seed={args.seed}", flush=True)
    if args.method == "fpn":
        result = run_fpn(args.dataset, family, args.seed, device,
                         args.output_prefix, args.batch_size)
    elif args.method == "swav":
        result = run_swav(args.dataset, family, args.seed, device,
                          args.output_prefix, args.batch_size, args.epochs)
    else:
        result = run_reconstruction(
            args.dataset, args.method, args.seed, device, args.output_prefix,
            args.batch_size, args.epochs)
    print(f"saved: {result['output']}", flush=True)


if __name__ == "__main__":
    main()
