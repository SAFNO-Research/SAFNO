# HARPEM: Harmonic Prediction with Exponential Memory for Day-Ahead Cloud Workload Forecasting

Use `from safno import HARPEM` to instantiate the model described in the paper. The original implementation name, `SAFNO`, remains valid in existing scripts, configuration files and checkpoints. Both names refer to the same PyTorch class. The command-line interface and the `build` factory are unchanged.

A five-day window is mapped to one day of predictions. A five-tap spectral filter and a low-rank frequency map model recurring load. A boundary head uses recent residuals to adjust the start of the forecast. Horizon-dependent shrinkage and channel-level gates act on the combined signal.

The full model has **24,616 trainable parameters** for either sampling interval. A batch of standardized series has shape `[batch, 5H, channels]` and its forecast has shape `[batch, H, channels]`. Use `H=144` for ten-minute observations or `H=288` for five-minute observations. Each trace has its own fitted model.

## Setup

Use Python 3.11. The reference environment used PyTorch 2.6.0, NumPy 1.26.4, pandas 2.2.3 and scikit-learn 1.6.1. The optional FIFO simulator and its tests need a C++17 compiler. Run commands from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For a CUDA machine, first install the PyTorch 2.6.0 build for the local driver. The evaluation in the study used FP32. Reproducing GPU latency also requires comparable hardware and load.

## Data

Obtain the traces from their original providers under the applicable terms. No trace data or fitted weights are redistributed here.

| Collection | Input to prepare | Day length | Channels after selection |
|---|---|---:|---:|
| [ByteDance CloudTimeSeriesData](https://huggingface.co/datasets/ByteDance/CloudTimeSeriesData) | One long-format CSV per service, with date, data and cols in original channel-major order | 144 | IaaS 93, FaaS 226, PaaS 426, RDS 1113 |
| [GWA-T-13 Materna](https://atlarge-research.com/gwa-t-13/) | One unpacked monthly directory with numerically named VM CSVs | 288 | MT1 433, MT2 436, MT3 417 |

The Materna traces were provided by Materna GmbH Information & Communications, Dortmund, Germany, through the Grid Workloads Archive. See [Kohne et al. (2014)](https://doi.org/10.1145/2676662.2676674) and [Kohne et al. (2016)](https://doi.org/10.1145/2904111.2904113). For the monthly CSV layout see the [Materna workload traces mirror](https://www.kaggle.com/datasets/kpiyush04/maternaworkloadtraces). The loader reads CPU usage in MHz, averages duplicate timestamps, retains VMs with an initial observation and at most 2% missing training values, and forward-fills missing samples. It keeps a separate observation mask. Different VM selection rules yield different cohorts.

```sh
python -m safno prepare faas data/Datasets/faas.csv data/faas
python -m safno prepare mt1 data/Materna-Trace-1 data/mt1
```

Preparation writes a new directory and refuses to overwrite an existing one. The development cutoff is floor(0.8 T) and the training cutoff is floor(0.875 times the development cutoff). Channel statistics are fit on the training prefix. Training loads only `dev.npz`. Evaluation windows retain the preceding five days of context and keep the entire target within the requested split. The stride is one sampling interval.

## Training and evaluation

```sh
python -m safno fit data/faas runs/faas.pt --seed 1310677432
python -m safno evaluate data/faas runs/faas.pt --split dev
python -m safno benchmark data/faas runs/faas.pt
```

Use `--device cpu` or `--device cuda` to select a device. Each fit uses 20 epochs, Adam, an initial learning rate of 0.001, a batch of 32 including a final partial batch if needed, MSE loss and the earliest minimum development MSE. A separate pseudorandom generator determines batch order. The exact epoch-end schedules are in [protocol.py](safno/protocol.py). Use the same seed for all models in a comparison. [seeds.json](seeds.json) supplies the 32 ByteDance seeds and the three shared historical Materna seeds.

Run the held-out evaluation after locking the design and the checkpoints.

```sh
python -m safno evaluate data/faas runs/faas.pt --split test --rates runs/faas-rates.npz
```

This command writes JSON scores to standard output. MSE and MAE use the training-standardized coordinates. SMAPE is a percentage on the physical scale with zero contribution when both operands are zero. Aggregation weights individual target elements, including all overlapping forecast windows. The observed-only mask is applied to targets. The optional FaaS rates file is created exclusively and contains derived input for the local simulation.

## Models and ablations

```python
from safno import HARPEM

model = HARPEM(h=144)
model.eval()
# x is an externally standardized float32 tensor of shape [B, 720, C].
# Use torch.inference_mode() around model(x) to enable the inference cache.
```

| Switch at fit time | Removed group |
|---|---|
| `--omit M1` | Daily sidebands and affine transport, with shared day-weight fallback |
| `--omit M2` | Low-rank cross-frequency map |
| `--omit M3` | Boundary head, spectral residual and detail correction |
| `--omit M4` | Horizon shrinkage and subsequent consensus and regime corrections |

For example, train the reduced model with `python -m safno fit data/faas runs/no-boundary.pt --seed 1310677432 --omit M3`. Whole-group ablations are separate fits. The following diagnostics use a single fitted full model on the development split.

```sh
python -m safno switches data/faas runs/faas.pt
python -m safno paths data/faas runs/faas.pt
PYTORCH_JIT=0 python -m safno paths data/faas runs/faas.pt
```

The first command reports per-lead MSE for each path intervention, the all-on error against ordinary inference, and activation rates across window-channel pairs. Downstream gates are recomputed. The path commands record absolute and scaled differences and 30 rotating blocks of ten synchronized calls per path for batches 1 and 32. They use the current device. The separate `benchmark` command runs 20 warmups and 100 forward timings per batch size. Control co-tenancy separately when comparing wall times.

The four optional baselines use the original [Fremer source revision](https://github.com/Henryye2000/Fremer/commit/a124262e40a2b984359830d65ae1c9b9ced3bc80) from Ye et al., [PVLDB 2025](https://doi.org/10.14778/3749646.3749656). Provide a trusted checkout on disk. The adapter imports its model files directly. Those files remain subject to upstream terms.

```sh
git clone https://github.com/Henryye2000/Fremer.git ../Fremer
git -C ../Fremer checkout a124262e40a2b984359830d65ae1c9b9ced3bc80
python -m safno fit data/faas runs/fremer.pt --model Fremer --fremer-root ../Fremer --seed 1310677432
python -m safno evaluate data/faas runs/fremer.pt --fremer-root ../Fremer --split test --rates runs/fremer-rates.npz
```

Use the same interface for `DLinear`, `NLinear` or `FITS`. Report each seed's pooled metrics, then average across paired seeds. For each comparator, the twelve ByteDance comparisons form one family for two-sided sign tests with ties excluded and Holm correction. The geometric error reduction is one minus the geometric mean of the ratios of the seed means.

## FaaS provisioning replay

```sh
c++ -std=c++17 -O3 replay/fifo.cpp -o replay/fifo
python replay/replay.py runs/faas-rates.npz --compare runs/fremer-rates.npz
python replay/replay.py runs/faas-rates.npz --reference persistence
```

This trace-driven FIFO simulation uses the first lead of each ten-minute refresh. Each function's positive training 95th percentile maps to 20 requests per second. Rates are floored, pods serve five requests per second, and each function receives 1 to 64 pods. Native sizing targets 70% utilization with 60 s scale-up and 300 s scale-down. Equal-budget allocation distributes the previous observation's aggregate capacity using predicted rates under a common 60 s or 300 s delay. The comparison checks request counts and equal-budget pod-seconds at each origin. The reported test policies were native and equal-300. The additional equal-60 comparison was a development diagnostic.

Mean response includes one second of service, waiting, and a total charge of ten seconds per timeout. The simulator averages per-origin means over overlapping 24-hour windows. For the historical CPU development replay use `--device cpu --split dev --rates` followed by a new filename. The `oracle` reference uses future demand and is for simulation analysis exclusively.

## Scope

This repository contains the model, preparation and evaluation code, optional baseline adapters, path diagnostics, replay and regression tests. The tests use constructed inputs to check implementation behavior. No credentials, training infrastructure, run logs or private checkpoints are required. The license applies to the original code in this repository.
