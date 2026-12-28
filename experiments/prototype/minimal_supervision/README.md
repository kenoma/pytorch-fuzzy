# Minimal-supervision reproduction scripts

This directory contains the source scripts used to reproduce the Fuzzy Prototype
Network (FPN) results reported in the arXiv draft. It intentionally contains
only Python source files and this document. Model checkpoints, datasets,
configurations, result JSON files, logs, figures, and notebooks are not copied
into this directory.

The article and its other derivatives are maintained in the separate `article`
submodule/repository.

## Included scripts

| Script | Purpose |
|---|---|
| `minimal_supervision.py` | Label-free inference, representative selection, membership classification, ridge controls, and result aggregation. |
| `run_minimal_supervision.py` | Runs the all-prototypes and graph-readout protocols and writes `minsup_*` artifacts. |
| `run_fixed_budget.py` | Runs the fixed-label-budget protocol and writes `fixedbudget_*` artifacts. |
| `baselines.py` | Architecture-matched baseline models, exact parameter accounting, metrics, and aggregation. |
| `baseline_worker.py` | Trains or evaluates one FPN, AE + k-means, VQ-VAE, or SwAV task. |
| `run_baselines.py` | Runs baseline tasks sequentially and writes `baselines_*` artifacts. |
| `run_freeze_multiseed.py` | Trains and evaluates the canonical configurations for additional seeds. |
| `make_class_galleries.py` | Creates class-centric USPS and Fashion-MNIST visualization galleries. |

## External repository dependencies

The scripts use the existing model and experiment code in this repository. These
files are dependencies, not files duplicated in this directory:

- `experiments/prototype/slop/champions.json` and the per-seed
  `champions_freeze_*.json` configurations;
- `experiments/prototype/slop/pfnb.py`, `run_label_free_study.py`,
  `run_champion_freeze.py`, `evaluate_label_free.py`, and
  `evaluate_sparse_activations.py`, together with their imports;
- `experiments/prototype/pnf_hyp_mnist`, `pnf_hyp_usps`, and `pnf_hyp_fashion`,
  including their model, data-loading, training, and checkpoint files.

`run_freeze_multiseed.py` deliberately uses the canonical `slop` directory for
configurations and generated multi-seed artifacts. The other drivers write their
default outputs to this directory. Use a new `--output-prefix` when a fresh set
of artifacts is required, so that archived runs are not overwritten.

## Requirements

- Python 3.8; the original environment used `F:\Python38\python.exe`.
- PyTorch and torchvision.
- NumPy, SciPy, scikit-learn, and Matplotlib.
- The `torchfuzzy` package used by the prototype models.
- The datasets under `experiments/data`. MNIST and Fashion-MNIST are downloaded
  by torchvision when necessary. The USPS loader uses `download=False`, so the
  USPS files must already be present.

The scripts use CUDA when it is available and otherwise use CPU. Set the
`FPN_PYTHON` environment variable to select a different Python executable for
subprocesses. In PowerShell, for example:

```powershell
$env:FPN_PYTHON = "F:\Python38\python.exe"
```

## Experimental protocol

The canonical configurations use label-free training. Ground-truth labels are
used only to simulate human labels for selected training images and to score
final predictions. The fixed-budget protocol uses budgets 10, 20, and 32. The
FPN and ridge classifiers use the same labeled representatives; the random
control uses randomly selected labeled images.

The article reports mean and sample standard deviation over seeds 0 through 9.
Clustering ACC uses optimal one-to-one cluster-to-class matching; fixed-budget
classification ACC is ordinary test classification accuracy.

The canonical model settings are stored in `slop/champions.json` and the
per-seed configuration files. In summary:

| Dataset | Family | Terms | Latent dimension | Encoder width | Sparse top-k | Sparse weight |
|---|---|---:|---:|---:|---:|---:|
| MNIST | Gaussian | 32 | 64 | 1.0 | 2 | 1.0 |
| USPS | Gaussian | 64 | 48 | 1.0 | 2 | 1.0 |
| Fashion-MNIST | Cauchy | 128 | 16 | 3.0 | 3 | 0.1 |

The main-phase losses are `centr,pull,ort,base_sparse`. Exact optimization,
augmentation, warmup, and checkpoint-selection settings remain in the external
configuration files.

## Reproduction commands

Run the commands from the repository root. Replace `python` with the appropriate
Python executable if needed.

```bash
# Train and evaluate the canonical multi-seed runs. Artifacts are written to slop.
python experiments/prototype/minimal_supervision/run_freeze_multiseed.py \
  --dataset all --seeds 1,2,3,4,5,6,7,8,9

# Evaluate all-prototypes and graph readouts for seeds 0 through 9.
python experiments/prototype/minimal_supervision/run_minimal_supervision.py \
  --dataset all --seeds 0,1,2,3,4,5,6,7,8,9 --gallery

# Evaluate the fixed label budgets for seeds 0 through 9.
python experiments/prototype/minimal_supervision/run_fixed_budget.py \
  --dataset all --seeds 0,1,2,3,4,5,6,7,8,9 --budgets 10,20,32

# Evaluate FPN and all architecture-matched baselines for seeds 0 through 9.
python experiments/prototype/minimal_supervision/run_baselines.py \
  --dataset all --methods fpn,ae_kmeans,vq_vae,swav \
  --seeds 0,1,2,3,4,5,6,7,8,9

# Create class-centric galleries. Existing seed-0 minsup results are reused when
# no local result file is present.
python experiments/prototype/minimal_supervision/make_class_galleries.py
```

Existing checkpoints and result files are reused by default. Use `--overwrite`
for the readout and baseline drivers when reevaluation is explicitly required.

## Generated artifacts

The readout and baseline drivers write the following prefixes to this directory:

- `minsup_*` — per-seed results, aggregated results, reports, manifests, galleries,
  and GPU logs;
- `fixedbudget_*` — fixed-budget results, aggregated results, reports, manifests,
  and GPU logs;
- `baselines_*` — per-seed baseline results and configurations, aggregated results,
  reports, manifests, and GPU logs;
- `class_gallery_*` — class-centric PNG galleries and their metadata.

The multi-seed driver writes `freeze_multiseed_*` artifacts and new canonical
configurations to `experiments/prototype/slop`. Checkpoints remain under the
corresponding `pnf_hyp_*/runs/` directories.

## Validation and scope

A syntax check can be run with:

```bash
python -m compileall -q experiments/prototype/minimal_supervision
```

The repository regression tests cover the underlying evaluation and aggregation
code:

```bash
python -m pytest -q \
  tests/test_baselines.py \
  tests/test_freeze_multiseed.py \
  tests/test_minimal_supervision.py
```

This package does not include a new SOTA table or label-free class-discovery
claim. Literature values remain the responsibility of the article and its cited
sources. The USPS known-K graph protocol can report community-count errors for
some seeds; those errors are retained in the result artifacts rather than being
silently replaced.
