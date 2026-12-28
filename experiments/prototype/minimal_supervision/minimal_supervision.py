"""Label-free prototype readout and minimal-supervision experiments.

The training checkpoints are immutable. Ground-truth labels are used only to
simulate human labels for selected training images and for final scoring.
"""
import json
import math
import os
import statistics
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.abspath(os.path.join(HERE, ".."))
SLOP_DIR = os.path.abspath(os.path.join(HERE, "..", "slop"))
sys.path.append(SLOP_DIR)

import pfnb  # noqa: E402
from run_label_free_study import write_json_atomic  # noqa: E402

DATASETS = ("mnist", "usps", "fashion")


def config_path(dataset, seed):
    """Return the canonical configuration stored with the slop pipeline."""
    return os.path.join(SLOP_DIR, f"champions_freeze_{dataset}_s{seed}.json")


def output_path(output_prefix, dataset, seed):
    return os.path.join(HERE, f"{output_prefix}_{dataset}_s{seed}.json")


def load_run(dataset, family, seed, device):
    """Load one explicit per-seed canonical config without changing the manifest."""
    path = config_path(dataset, seed)
    previous = pfnb.CHAMPIONS_JSON
    pfnb.CHAMPIONS_JSON = path
    try:
        mdl = pfnb.load(dataset, family, device)
    finally:
        pfnb.CHAMPIONS_JSON = previous
    return mdl, path


def infer_run(mdl, batch_size=4096):
    """Return embeddings and analytic log-memberships for train and test."""
    common, model = mdl["common"], mdl["model"]
    with torch.inference_mode():
        z_tr, _ = common.infer(model, mdl["xtr"], batch_size)
        z_te, _ = common.infer(model, mdl["xte"], batch_size)
        log_tr = pfnb._log_membership_rx2(
            model.fuzzy, model.fuzzy._rx2(z_tr))
        log_te = pfnb._log_membership_rx2(
            model.fuzzy, model.fuzzy._rx2(z_te))
    return {
        "z_tr": z_tr.detach().cpu().numpy(),
        "z_te": z_te.detach().cpu().numpy(),
        "log_mu_tr": log_tr.detach().cpu().numpy(),
        "log_mu_te": log_te.detach().cpu().numpy(),
    }


def group_log_memberships(log_mu, term_to_group, n_groups=None):
    """Log-sum-exp aggregation of terms belonging to each group."""
    log_mu = np.asarray(log_mu)
    term_to_group = np.asarray(term_to_group, dtype=np.int64)
    if n_groups is None:
        n_groups = int(term_to_group.max()) + 1
    columns = []
    for group in range(n_groups):
        indices = np.flatnonzero(term_to_group == group)
        if indices.size == 0:
            columns.append(np.full(log_mu.shape[0], -np.inf))
        else:
            columns.append(np.logaddexp.reduce(log_mu[:, indices], axis=1))
    return np.stack(columns, axis=1)


def select_representatives(group_scores, n_reps=1):
    """Select unique training images using scores only, never labels.

    Groups are visited in their stable ID order. For each group, the highest
    scoring unused image is selected. This makes the label budget explicit and
    prevents one image from being counted as several human annotations.
    """
    scores = np.asarray(group_scores)
    n_samples, n_groups = scores.shape
    if n_reps < 1 or n_groups * n_reps > n_samples:
        raise ValueError("not enough samples for requested representatives")
    used = np.zeros(n_samples, dtype=bool)
    indices, groups = [], []
    for group in range(n_groups):
        order = np.argsort(-scores[:, group], kind="stable")
        chosen = 0
        for index in order:
            if used[index]:
                continue
            used[index] = True
            indices.append(int(index))
            groups.append(int(group))
            chosen += 1
            if chosen == n_reps:
                break
        if chosen != n_reps:
            raise ValueError(f"could not select representatives for group {group}")
    return np.asarray(indices, dtype=np.int64), np.asarray(groups, dtype=np.int64)


def term_candidates(log_mu_tr, p_base):
    """Rank term representatives without labels for fixed-budget selection."""
    indices, groups = select_representatives(log_mu_tr)
    support = (np.asarray(log_mu_tr) > math.log(p_base)).sum(axis=0)
    confidence = np.asarray(log_mu_tr).max(axis=0)
    # Support is primary; confidence and stable term ID break ties.
    ranking = np.lexsort((groups, -confidence[groups], -support[groups]))
    return indices, groups, ranking


def fixed_budget_term_protocol(inferred, y_tr, y_te, p_base, budget,
                               candidates, random_order):
    """Evaluate one fixed label budget using only term-level prototypes."""
    log_tr = inferred["log_mu_tr"]
    n_terms = log_tr.shape[1]
    if budget < 1 or budget > n_terms or budget > len(random_order):
        raise ValueError("invalid fixed label budget")
    candidate_indices, candidate_groups, ranking = candidates
    chosen = ranking[:budget]
    rep_indices = candidate_indices[chosen]
    rep_groups = candidate_groups[chosen]
    rep_labels = np.asarray(y_tr, dtype=np.int64)[rep_indices]
    term_labels = np.full(n_terms, -1, dtype=np.int64)
    term_labels[rep_groups] = rep_labels
    classifier = classification_metrics(
        inferred["log_mu_te"], np.arange(n_terms, dtype=np.int64), term_labels,
        y_te, p_base, labeled_groups=rep_groups)
    baseline = ridge_baseline(
        inferred["z_tr"], inferred["z_te"], rep_indices, rep_labels, y_te)
    random_indices = np.asarray(random_order[:budget], dtype=np.int64)
    random_labels = np.asarray(y_tr, dtype=np.int64)[random_indices]
    random_baseline = ridge_baseline(
        inferred["z_tr"], inferred["z_te"], random_indices, random_labels, y_te)
    return {
        "status": "ok", "budget": int(budget), "n_labeled": int(budget),
        "n_labeled_classes": int(len(np.unique(rep_labels))),
        "representative_indices": rep_indices.tolist(),
        "representative_groups": rep_groups.tolist(),
        "representative_labels": rep_labels.tolist(),
        "classifier": classifier, "baseline": baseline,
        "random_control": {
            "selection": "random training images; nested permutation per seed",
            "n_labeled": int(budget),
            "n_labeled_classes": int(len(np.unique(random_labels))),
            "representative_indices": random_indices.tolist(),
            "representative_labels": random_labels.tolist(),
            "baseline": random_baseline,
        },
    }


def ridge_baseline(z_tr, z_te, rep_indices, rep_labels, y_te, ridge=1.0):
    """Deterministic linear control fitted on exactly the labeled representatives."""
    z_tr = np.asarray(z_tr, dtype=np.float64)
    z_te = np.asarray(z_te, dtype=np.float64)
    rep_indices = np.asarray(rep_indices, dtype=np.int64)
    rep_labels = np.asarray(rep_labels, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)
    classes = np.unique(rep_labels)
    mean = z_tr.mean(axis=0)
    std = z_tr.std(axis=0) + 1e-6
    x = (z_tr[rep_indices] - mean) / std
    xt = (z_te - mean) / std
    x = np.column_stack([x, np.ones(x.shape[0])])
    xt = np.column_stack([xt, np.ones(xt.shape[0])])
    targets = np.zeros((x.shape[0], len(classes)), dtype=np.float64)
    for row, label in enumerate(rep_labels):
        targets[row, int(np.flatnonzero(classes == label)[0])] = 1.0
    regularizer = ridge * np.eye(x.shape[1])
    regularizer[-1, -1] = 0.0
    try:
        weights = np.linalg.solve(x.T @ x + regularizer, x.T @ targets)
    except np.linalg.LinAlgError:
        weights = np.linalg.lstsq(x.T @ x + regularizer, x.T @ targets, rcond=None)[0]
    pred = classes[np.argmax(xt @ weights, axis=1)]
    return {"accuracy": float(np.mean(pred == y_te))}


def classification_metrics(log_mu_te, term_to_group, group_labels, y_te, p_base,
                           labeled_groups=None):
    """Classify by label-free membership aggregation over labeled groups."""
    log_mu_te = np.asarray(log_mu_te)
    term_to_group = np.asarray(term_to_group, dtype=np.int64)
    group_labels = np.asarray(group_labels, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)
    if labeled_groups is None:
        labeled_groups = np.arange(group_labels.size, dtype=np.int64)
    else:
        labeled_groups = np.asarray(labeled_groups, dtype=np.int64)
    classes = np.unique(group_labels[labeled_groups])
    scores = []
    for label in classes:
        groups = labeled_groups[group_labels[labeled_groups] == label]
        terms = np.flatnonzero(np.isin(term_to_group, groups))
        if terms.size == 0:
            scores.append(np.full(log_mu_te.shape[0], -np.inf))
        else:
            scores.append(np.logaddexp.reduce(log_mu_te[:, terms], axis=1))
    scores = np.stack(scores, axis=1)
    pred = classes[np.argmax(scores, axis=1)]
    active = log_mu_te.max(axis=1) > math.log(p_base)
    covered = active.sum()
    return {
        "accuracy": float(np.mean(pred == y_te)),
        "covered_accuracy": (float(np.mean(pred[active] == y_te[active]))
                             if covered else 0.0),
        "coverage": float(active.mean()),
        "n_test": int(y_te.size),
        "n_covered": int(covered),
        "predicted_classes": classes.tolist(),
    }


def clustering_metrics(log_mu_te, term_to_group, y_te):
    """Evaluate a partition only after labels are revealed."""
    pred = np.asarray(term_to_group, dtype=np.int64)[np.asarray(log_mu_te).argmax(axis=1)]
    acc, _ = pfnb.hungarian_acc(pred, y_te)
    ari, nmi = pfnb.ari_nmi(pred, y_te)
    purity, caa = pfnb.purity_caa(pred, y_te)
    return {
        "acc": float(acc), "purity": float(purity), "ari": float(ari),
        "nmi": float(nmi), "caa": float(caa),
        "n_test_clusters": int(len(np.unique(pred))),
    }


def evaluate_partition(inferred, y_tr, y_te, p_base, term_to_group,
                       n_groups, graph_meta=None):
    """Run representative labeling, membership classification and ridge control."""
    log_tr = inferred["log_mu_tr"]
    if term_to_group is None:
        term_to_group = np.arange(log_tr.shape[1], dtype=np.int64)
    term_to_group = np.asarray(term_to_group, dtype=np.int64)
    if graph_meta is None:
        group_scores = log_tr
    else:
        group_scores = group_log_memberships(log_tr, term_to_group, n_groups)
    rep_indices, rep_groups = select_representatives(group_scores)
    rep_labels = np.asarray(y_tr, dtype=np.int64)[rep_indices]
    group_labels = np.zeros(n_groups, dtype=np.int64)
    group_labels[rep_groups] = rep_labels
    result = {
        "status": "ok",
        "n_groups": int(n_groups),
        "n_labeled": int(rep_indices.size),
        "representative_indices": rep_indices.tolist(),
        "representative_groups": rep_groups.tolist(),
        "representative_labels": rep_labels.tolist(),
        "classifier": classification_metrics(
            inferred["log_mu_te"], term_to_group, group_labels, y_te, p_base),
        "baseline": ridge_baseline(
            inferred["z_tr"], inferred["z_te"], rep_indices, rep_labels, y_te),
    }
    if graph_meta is not None:
        result.update(graph_meta)
        result["clustering"] = clustering_metrics(
            inferred["log_mu_te"], term_to_group, y_te)
    return result


def graph_partition(inferred, y_tr, y_te, p_base, n_classes, mode):
    """Evaluate auto or strict known-K graph readout, preserving failures."""
    log_tr = inferred["log_mu_tr"]
    try:
        labels, _, resolution, modularity = pfnb.graph_communities(
            np.zeros_like(log_tr), p_base, n_classes, mode=mode,
            log_mu_tr=log_tr)
    except RuntimeError as exc:
        return {"status": "error", "error": str(exc),
                "requested_communities": int(n_classes)}
    n_groups = int(len(np.unique(labels)))
    meta = {
        "n_communities": n_groups,
        "resolution": float(resolution),
        "modularity": float(modularity),
        "community_sizes": sorted(
            [int((labels == group).sum()) for group in np.unique(labels)],
            reverse=True),
        "degenerate": bool(n_groups <= 1 or n_groups == log_tr.shape[1]),
    }
    return evaluate_partition(
        inferred, y_tr, y_te, p_base, labels, n_groups, graph_meta=meta)


def save_gallery(x_tr, representatives, path, max_groups=24):
    """Save a montage of selected training images; labels are simulated human labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    indices = np.asarray(representatives["representative_indices"], dtype=np.int64)
    labels = np.asarray(representatives["representative_labels"], dtype=np.int64)
    groups = np.asarray(representatives["representative_groups"], dtype=np.int64)
    count = min(max_groups, len(indices))
    indices, labels, groups = indices[:count], labels[:count], groups[:count]
    columns = min(6, max(1, count))
    rows = int(math.ceil(count / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.0 * columns, 2.2 * rows),
                             squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    images = x_tr[torch.as_tensor(indices, device=x_tr.device)].detach().cpu().numpy()
    for axis, image, label, group in zip(axes.flat, images, labels, groups):
        axis.imshow(image[0], cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(f"g{int(group)}: y={int(label)}", fontsize=9)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"path": path, "n_prototypes": int(count),
            "representative_indices": indices.tolist(),
            "representative_labels": labels.tolist()}


def evaluate_seed(dataset, family, seed, device, output_prefix="minsup",
                  make_gallery=False, batch_size=4096):
    """Evaluate one checkpoint and write one self-contained JSON result."""
    mdl, config = load_run(dataset, family, seed, device)
    output = output_path(output_prefix, dataset, seed)
    try:
        inferred = infer_run(mdl, batch_size)
        y_tr = mdl["ytr"].detach().cpu().numpy()
        y_te =mdl["yte"].detach().cpu().numpy()
        args = mdl.get("args", {})
        p_base = float(args.get("p_base", 0.25))
        n_classes = int(len(np.unique(y_tr)))
        n_terms = int(inferred["log_mu_tr"].shape[1])
        result = {
            "status": "ok", "dataset": dataset, "family": family, "seed": int(seed),
            "tag": f"freeze_{dataset}_s{seed}", "config": config,
            "checkpoint": os.path.join(PROTO, f"pnf_hyp_{dataset}", "runs",
                                       f"freeze_{dataset}_s{seed}", "ckpt.pt"),
            "output": output, "p_base": p_base, "n_terms": n_terms,
            "selection": {
                "representative_rule": "highest log-membership; unique images; stable group order",
                "human_labels": "ground-truth labels of selected training images",
                "test_labels": "final evaluation only",
            },
            "protocols": {
                "term": evaluate_partition(
                    inferred, y_tr, y_te, p_base, None, n_terms),
            },
        }
        for mode, name in (("auto", "graph_auto"), ("prior", "graph_prior")):
            result["protocols"][name] = graph_partition(
                inferred, y_tr, y_te, p_base, n_classes, mode)
        if make_gallery:
            representatives = result["protocols"]["graph_auto"]
            if representatives.get("status") != "ok":
                representatives = result["protocols"]["term"]
            gallery_path = os.path.join(
                HERE, f"{output_prefix}_{dataset}_s{seed}_gallery.png")
            result["gallery"] = save_gallery(mdl["xtr"], representatives, gallery_path)
        write_json_atomic(output, result)
        return result
    finally:
        del mdl
        if device == "cuda":
            torch.cuda.empty_cache()


def evaluate_fixed_budget_seed(dataset, family, seed, device,
                               output_prefix="fixedbudget",
                               budgets=(10, 20, 32), batch_size=4096):
    """Evaluate several fixed label budgets with one checkpoint inference."""
    budgets = tuple(int(value) for value in budgets)
    if not budgets or len(set(budgets)) != len(budgets) or any(
            value < 1 for value in budgets):
        raise ValueError("budgets must be unique positive integers")
    mdl, config = load_run(dataset, family, seed, device)
    output = output_path(output_prefix, dataset, seed)
    try:
        inferred = infer_run(mdl, batch_size)
        y_tr = mdl["ytr"].detach().cpu().numpy()
        y_te = mdl["yte"].detach().cpu().numpy()
        p_base = float(mdl.get("args", {}).get("p_base", 0.25))
        candidates = term_candidates(inferred["log_mu_tr"], p_base)
        random_order = np.random.default_rng(10000 + int(seed)).permutation(
            len(y_tr))
        result = {
            "status": "ok", "dataset": dataset, "family": family,
            "seed": int(seed), "tag": f"freeze_{dataset}_s{seed}",
            "config": config,
            "checkpoint": os.path.join(PROTO, f"pnf_hyp_{dataset}", "runs",
                                       f"freeze_{dataset}_s{seed}", "ckpt.pt"),
            "output": output, "p_base": p_base, "budgets": list(budgets),
            "selection": {
                "rule": "label-free term support, then confidence and stable term ID",
                "human_labels": "ground-truth labels of selected training images",
                "random_control": "nested random permutation; seed=10000+training seed",
                "test_labels": "final evaluation only",
            },
            "budget_results": {},
        }
        for budget in budgets:
            result["budget_results"][str(budget)] = fixed_budget_term_protocol(
                inferred, y_tr, y_te, p_base, budget, candidates, random_order)
        write_json_atomic(output, result)
        return result
    finally:
        del mdl
        if device == "cuda":
            torch.cuda.empty_cache()


def _summary(values):
    values = [float(value) for value in values]
    return {"mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values), "values": values}


METRIC_PATHS = {
    "term": {
        "n_labeled": ("n_labeled",),
        "classifier_accuracy": ("classifier", "accuracy"),
        "classifier_covered_accuracy": ("classifier", "covered_accuracy"),
        "coverage": ("classifier", "coverage"),
        "baseline_accuracy": ("baseline", "accuracy"),
    },
    "graph_auto": {
        "n_labeled": ("n_labeled",), "n_communities": ("n_communities",),
        "clustering_acc": ("clustering", "acc"),
        "clustering_purity": ("clustering", "purity"),
        "clustering_ari": ("clustering", "ari"),
        "clustering_nmi": ("clustering", "nmi"),
        "classifier_accuracy": ("classifier", "accuracy"),
        "classifier_covered_accuracy": ("classifier", "covered_accuracy"),
        "coverage": ("classifier", "coverage"),
        "baseline_accuracy": ("baseline", "accuracy"),
    },
}
METRIC_PATHS["graph_prior"] = METRIC_PATHS["graph_auto"]


def aggregate_results(rows, output):
    """Aggregate per-seed rows with sample SD and explicit error propagation."""
    if not rows:
        raise ValueError("at least one result row is required")
    datasets = sorted({row["dataset"] for row in rows})
    result = {"inputs": [row.get("output", "") for row in rows], "datasets": {}}
    for dataset in datasets:
        subset = [row for row in rows if row["dataset"] == dataset]
        families = {row["family"] for row in subset}
        if len(families) != 1:
            raise ValueError(f"multiple families for {dataset}")
        family = next(iter(families))
        entry = {"family": family,
                 "seeds": [int(row["seed"]) for row in subset],
                 "n_seeds": len(subset), "protocols": {}}
        for protocol in ("term", "graph_auto", "graph_prior"):
            protocol_rows = [row["protocols"][protocol] for row in subset]
            if any(row.get("status") == "error" for row in protocol_rows):
                entry["protocols"][protocol] = {
                    "status": "error",
                    "errors": [row.get("error") for row in protocol_rows],
                }
                continue
            metrics = {}
            for name, path in METRIC_PATHS[protocol].items():
                values = []
                for row in protocol_rows:
                    value = row
                    for key in path:
                        value = value[key]
                    values.append(value)
                metrics[name] = _summary(values)
            entry["protocols"][protocol] = {"status": "ok", "metrics": metrics}
        result["datasets"][dataset] = entry
    write_json_atomic(output, result)
    return result


FIXED_BUDGET_METRIC_PATHS = {
    "n_labeled": ("n_labeled",),
    "n_labeled_classes": ("n_labeled_classes",),
    "classifier_accuracy": ("classifier", "accuracy"),
    "classifier_covered_accuracy": ("classifier", "covered_accuracy"),
    "coverage": ("classifier", "coverage"),
    "baseline_accuracy": ("baseline", "accuracy"),
    "random_baseline_accuracy": ("random_control", "baseline", "accuracy"),
    "random_n_labeled_classes": ("random_control", "n_labeled_classes"),
}


def aggregate_fixed_budget_results(rows, output):
    """Aggregate fixed-budget rows with sample SD for every budget."""
    if not rows:
        raise ValueError("at least one fixed-budget result row is required")
    datasets = sorted({row["dataset"] for row in rows})
    result = {"inputs": [row.get("output", "") for row in rows], "datasets": {}}
    for dataset in datasets:
        subset = [row for row in rows if row["dataset"] == dataset]
        families = {row["family"] for row in subset}
        if len(families) != 1:
            raise ValueError(f"multiple families for {dataset}")
        expected = set(subset[0]["budget_results"])
        if any(set(row["budget_results"]) != expected for row in subset):
            raise ValueError(f"inconsistent budgets for {dataset}")
        entry = {
            "family": next(iter(families)),
            "seeds": [int(row["seed"]) for row in subset],
            "n_seeds": len(subset), "budgets": {},
        }
        for budget in sorted(expected, key=int):
            protocol_rows = [row["budget_results"][budget] for row in subset]
            if any(row.get("status") == "error" for row in protocol_rows):
                entry["budgets"][budget] = {
                    "status": "error",
                    "errors": [row.get("error") for row in protocol_rows],
                }
                continue
            metrics = {}
            for name, path in FIXED_BUDGET_METRIC_PATHS.items():
                values = []
                for row in protocol_rows:
                    value = row
                    for key in path:
                        value = value[key]
                    values.append(value)
                metrics[name] = _summary(values)
            entry["budgets"][budget] = {"status": "ok", "metrics": metrics}
        result["datasets"][dataset] = entry
    write_json_atomic(output, result)
    return result
