"""Create class-centric galleries from existing label-free term representatives."""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SLOP_DIR = os.path.abspath(os.path.join(HERE, "..", "slop"))
sys.path.insert(0, HERE)
sys.path.append(SLOP_DIR)

from minimal_supervision import infer_run, load_run  # noqa: E402
from run_label_free_study import write_json_atomic  # noqa: E402

FASHION_CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def load_family(dataset):
    with open(os.path.join(SLOP_DIR, "champions.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    return next(iter(manifest[dataset]))


def make_gallery(dataset, device="cuda"):
    family = load_family(dataset)
    source = os.path.join(HERE, f"minsup_{dataset}_s0.json")
    if not os.path.exists(source):
        # Reuse the archived seed-0 result when no local rerun exists.
        source = os.path.join(SLOP_DIR, f"minsup_{dataset}_s0.json")
    with open(source, encoding="utf-8") as handle:
        result = json.load(handle)
    protocol = result["protocols"]["term"]
    candidate_indices = np.asarray(protocol["representative_indices"], dtype=np.int64)
    candidate_groups = np.asarray(protocol["representative_groups"], dtype=np.int64)
    candidate_labels = np.asarray(protocol["representative_labels"], dtype=np.int64)

    mdl, config = load_run(dataset, family, 0, device)
    output = os.path.join(HERE, f"class_gallery_{dataset}_s0.png")
    metadata_path = os.path.join(HERE, f"class_gallery_{dataset}_s0.json")
    try:
        inferred = infer_run(mdl, batch_size=4096)
        log_mu = inferred["log_mu_tr"]
        scores = log_mu[candidate_indices, candidate_groups]
        selected = []
        used = set()
        for class_id in range(10):
            candidates = np.flatnonzero(candidate_labels == class_id)
            if candidates.size == 0:
                raise RuntimeError(f"no representative for class {class_id}")
            order = candidates[np.argsort(-scores[candidates], kind="stable")]
            chosen = next((int(i) for i in order if int(candidate_indices[i]) not in used), None)
            if chosen is None:
                raise RuntimeError(f"could not select a unique representative for class {class_id}")
            used.add(int(candidate_indices[chosen]))
            selected.append({
                "class": int(class_id),
                "index": int(candidate_indices[chosen]),
                "term": int(candidate_groups[chosen]),
                "score": float(scores[chosen]),
            })

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        indices = [row["index"] for row in selected]
        images = mdl["xtr"][torch.as_tensor(indices, device=mdl["xtr"].device)]
        images = images.detach().cpu().numpy()
        if dataset == "fashion":
            titles = [FASHION_CLASS_NAMES[row["class"]] for row in selected]
        else:
            titles = [str(row["class"]) for row in selected]
        fig, axes = plt.subplots(2, 5, figsize=(10, 4.2), squeeze=False)
        for axis, image, title in zip(axes.flat, images, titles):
            axis.imshow(image[0], cmap="gray", vmin=0.0, vmax=1.0)
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)
        metadata = {
            "dataset": dataset, "seed": 0, "source": source, "config": config,
            "checkpoint": result["checkpoint"], "output": output,
            "selection": "highest own-term log-membership among existing label-free term representatives; labels used only for display",
            "class_names": FASHION_CLASS_NAMES if dataset == "fashion" else list(range(10)),
            "selected": selected,
        }
        write_json_atomic(metadata_path, metadata)
        print(f"saved: {output}")
        print(f"saved metadata: {metadata_path}")
        return output, metadata_path
    finally:
        del mdl
        if device == "cuda":
            torch.cuda.empty_cache()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for dataset in ("usps", "fashion"):
        make_gallery(dataset, device)


if __name__ == "__main__":
    main()
