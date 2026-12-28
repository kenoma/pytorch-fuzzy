"""Architecture-matched unsupervised baselines and evaluation utilities."""
import json
import math
import os
import statistics
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.abspath(os.path.join(HERE, ".."))
SLOP_DIR = os.path.abspath(os.path.join(HERE, "..", "slop"))
sys.path.append(SLOP_DIR)

import pfnb  # noqa: E402
from run_label_free_study import write_json_atomic  # noqa: E402

DATASETS = ("mnist", "usps", "fashion")
METHODS = ("fpn", "ae_kmeans", "vq_vae", "swav")


class BaselineEncoder(nn.Module):
    """The same convolutional encoder as the canonical FPN models."""

    def __init__(self, latent_dim, width_mult=1.0, input_size=28):
        super().__init__()
        def w(ch):
            return max(1, int(round(ch * width_mult)))
        if input_size == 28:
            feature_size = 4
        elif input_size == 16:
            feature_size = 2
        else:
            raise ValueError("unsupported input size")
        self.conv = nn.Sequential(
            nn.Conv2d(1, w(24), 3, stride=2, padding=1), nn.BatchNorm2d(w(24)),
            nn.ReLU(),
            nn.Conv2d(w(24), w(48), 3, stride=2, padding=1),
            nn.BatchNorm2d(w(48)), nn.ReLU(),
            nn.Conv2d(w(48), w(48), 3, stride=2, padding=1),
            nn.BatchNorm2d(w(48)), nn.ReLU(), nn.Flatten())
        self.head = nn.Sequential(
            nn.Linear(w(48) * feature_size * feature_size, w(64)), nn.ReLU(),
            nn.Linear(w(64), latent_dim))

    def forward(self, x):
        return self.head(self.conv(x))


class LowRankDecoder(nn.Module):
    """Low-rank decoder with an exact, masked output-bias parameter budget."""

    def __init__(self, latent_dim, output_shape, rank, bias_count):
        super().__init__()
        self.output_shape = tuple(output_shape)
        pixels = int(np.prod(output_shape))
        if not 0 <= bias_count <= pixels:
            raise ValueError("invalid output bias count")
        self.w1 = nn.Linear(latent_dim, rank, bias=False)
        self.w2 = nn.Linear(rank, pixels, bias=False)
        mask = torch.zeros(pixels, dtype=torch.bool)
        mask[:bias_count] = True
        self.register_buffer("bias_mask", mask)
        self.bias = nn.Parameter(torch.zeros(bias_count))

    def forward(self, z):
        out = self.w2(F.relu(self.w1(z)))
        if self.bias.numel():
            out = out.clone()
            out[:, self.bias_mask] += self.bias
        return out.view(-1, *self.output_shape)


class AutoencoderBaseline(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


class VQBaseline(nn.Module):
    def __init__(self, encoder, decoder, codebook):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.codebook = codebook

    def forward(self, x):
        z = self.encoder(x)
        distances = torch.cdist(z, self.codebook).pow(2)
        indices = distances.argmin(dim=1)
        quantized = self.codebook[indices]
        straight_through = z + (quantized - z).detach()
        return self.decoder(straight_through), z, quantized, indices


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def fpn_fuzzy_parameters(n_terms, latent_dim):
    """Parameters of the single-layer Gaussian/Cauchy fuzzy layer."""
    return int(n_terms * (2 * latent_dim + latent_dim * (latent_dim - 1) // 2))


def decoder_hyperparameters(latent_dim, pixels, parameter_budget):
    """Find rank and masked-bias count with an exact parameter budget."""
    width = latent_dim + pixels
    candidates = []
    for rank in range(1, parameter_budget // width + 1):
        bias_count = parameter_budget - rank * width
        if 0 <= bias_count <= pixels:
            candidates.append((rank, bias_count))
    if not candidates:
        raise ValueError("no exact low-rank decoder parameterization")
    # Prefer a balanced trainable bias mask; rank is the secondary key.
    return min(candidates, key=lambda row: (abs(row[1] - pixels / 2), -row[0]))


def make_baseline_model(dataset, args, method, device):
    """Construct an AE or VQ model with exactly the FPN total parameter budget."""
    input_size = 16 if dataset == "usps" else 28
    latent_dim = int(args["latent_dim"])
    width = float(args.get("enc_width", 1.0))
    n_terms = int(args["d_fuzzy"])
    encoder = BaselineEncoder(latent_dim, width, input_size).to(device)
    encoder_params = count_parameters(encoder)
    fuzzy_params = fpn_fuzzy_parameters(n_terms, latent_dim)
    pixels = input_size * input_size
    codebook_params = n_terms * latent_dim if method == "vq_vae" else 0
    decoder_budget = fuzzy_params - codebook_params
    rank, bias_count = decoder_hyperparameters(latent_dim, pixels, decoder_budget)
    decoder = LowRankDecoder(
        latent_dim, (1, input_size, input_size), rank, bias_count).to(device)
    if method == "ae_kmeans":
        model = AutoencoderBaseline(encoder, decoder).to(device)
    elif method == "vq_vae":
        codebook = nn.Parameter(
            torch.randn(n_terms, latent_dim, device=device) * 0.1)
        model = VQBaseline(encoder, decoder, codebook).to(device)
    else:
        raise ValueError(method)
    metadata = {
        "encoder_params": int(encoder_params),
        "decoder_params": int(count_parameters(decoder)),
        "codebook_params": int(codebook_params),
        "total_params": int(count_parameters(model)),
        "fpn_total_params": int(encoder_params + fuzzy_params),
        "parameter_difference": int(count_parameters(model) -
                                     (encoder_params + fuzzy_params)),
        "decoder_rank": int(rank), "decoder_bias_count": int(bias_count),
    }
    if metadata["parameter_difference"] != 0:
        raise RuntimeError(f"parameter mismatch: {metadata}")
    return model, metadata


def load_dataset(dataset, device):
    common = pfnb.get_common(dataset)
    loader = getattr(common, pfnb.DATASETS[dataset][1])
    return common, loader(device)


def infer_encoder(encoder, x, batch_size=4096):
    encoder.eval()
    values = []
    with torch.inference_mode():
        for i in range(0, x.shape[0], batch_size):
            values.append(encoder(x[i:i + batch_size]))
    return torch.cat(values).detach().cpu().numpy()


def evaluate_predictions(pred_tr, pred_te, y_tr, y_te):
    pred_tr = np.asarray(pred_tr, dtype=np.int64)
    pred_te = np.asarray(pred_te, dtype=np.int64)
    y_tr = np.asarray(y_tr, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)
    acc, _ = pfnb.hungarian_acc(pred_te, y_te)
    ari, nmi = pfnb.ari_nmi(pred_te, y_te)
    purity, caa = pfnb.purity_caa(pred_te, y_te)
    return {
        "acc": float(acc), "purity": float(purity), "ari": float(ari),
        "nmi": float(nmi), "caa": float(caa),
        "n_clusters": int(len(np.unique(pred_te))),
        "n_train_clusters": int(len(np.unique(pred_tr))),
    }


def evaluate_kmeans(z_tr, z_te, y_tr, y_te, n_clusters, seed):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=n_clusters, n_init=3, max_iter=300,
                random_state=int(seed))
    pred_tr = km.fit_predict(z_tr)
    pred_te = km.predict(z_te)
    result = evaluate_predictions(pred_tr, pred_te, y_tr, y_te)
    result["inertia"] = float(km.inertia_)
    return result


def evaluate_vq(model, x_tr, x_te, y_tr, y_te, batch_size=4096):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for x in (x_tr, x_te):
            values = []
            for i in range(0, x.shape[0], batch_size):
                z = model.encoder(x[i:i + batch_size])
                values.append(torch.cdist(z, model.codebook).argmin(dim=1))
            predictions.append(torch.cat(values).cpu().numpy())
    return evaluate_predictions(predictions[0], predictions[1], y_tr, y_te)


def output_path(output_prefix, method, dataset, seed):
    return os.path.join(HERE, f"{output_prefix}_{method}_{dataset}_s{seed}.json")


def _summary(values):
    values = [float(value) for value in values]
    return {"mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values), "values": values}


METRICS = ("acc", "purity", "ari", "nmi", "caa", "n_clusters",
           "n_train_clusters", "total_params", "fpn_total_params",
           "parameter_difference")


def aggregate_baseline_results(rows, output):
    if not rows:
        raise ValueError("at least one baseline result is required")
    result = {"inputs": [row.get("output", "") for row in rows],
              "datasets": {}}
    for dataset in sorted({row["dataset"] for row in rows}):
        subset = [row for row in rows if row["dataset"] == dataset]
        entry = {"methods": {}}
        for method in sorted({row["method"] for row in subset}):
            method_rows = [row for row in subset if row["method"] == method]
            metrics = {}
            for name in METRICS:
                if all(name in row for row in method_rows):
                    metrics[name] = _summary([row[name] for row in method_rows])
            entry["methods"][method] = {
                "seeds": [int(row["seed"]) for row in method_rows],
                "n_seeds": len(method_rows), "metrics": metrics,
            }
        result["datasets"][dataset] = entry
    write_json_atomic(output, result)
    return result
