# QI-SPINN Paper Implementation

Official experimental code, hyperparameter configurations, processed evaluation outputs, statistical tables, and 600-DPI figures for:

> **QI-SPINN: Fast Cayley-unitary spectral physics-informed neural networks for conservative, dissipative, driven, and fault-switching dynamical systems**  
> Sema Bayraktar (Corresponding Author)

## Repository Contents

```text
QI-SPINN-Paper/
├── models.py                    # QI-SPINN architectures (CayleySpectralUnitary, MultiScaleQIFeatures,
│                                #   CayleyOrthogonalResidualBlock, UnitaryTrunkMLP, DirectPINN_v2,
│                                #   PiecewiseDirectPINN_v2, StructuredVectorField_v2)
├── runner.py                    # Training and evaluation loops for Track 1, SMIB fault switching, and Track 2
├── run_exp2.py                  # Suite orchestrator, matched-parameter width search, and summary aggregation
├── analyze_and_plot_exp2.py     # Statistical testing (Holm-Bonferroni Welch t / MWU / Cliff's delta),
│                                #   table export, and 600-DPI figure plotting
├── verify_reproducibility.py    # Standalone script that recomputes & verifies all reported statistics from CSVs
├── configs/
│   ├── exp2_track1.yaml         # Suite 1: 9 dynamical systems x 5 models x 3 seeds (135 runs)
│   ├── exp2_smib_fault.yaml     # Suite 2: Kundur SMIB 3-phase fault x 4 models x 3 seeds (12 runs)
│   ├── exp2_track2.yaml         # Suite 3: 8 dynamical systems x 5 vector fields x 3 seeds (120 runs)
│   └── exp2_*/                  # Frozen per-run YAML configurations (all 267 runs)
├── results/
│   ├── environment.json         # Reference GPU execution software versions
│   ├── processed/               # Per-run metrics and completion statuses for all 267 runs
│   └── statistics/              # Aggregated per-benchmark statistics and Holm-Bonferroni comparison tables
├── tables/                      # Exported summary & statistical tables (csv/, latex/, markdown/)
├── figures/                     # Published 600-DPI PNG figures corresponding to Figures 1-4
├── logs/                        # Sanitized training runner logs
├── requirements.txt             # Python dependencies
└── .gitignore
```

## Compute Environment (Reference GPU Runs)

- **Hardware:** NVIDIA RTX 5000 Ada Generation (`cuda:0`, IEEE `float64`)
- **OS / Architecture:** Linux `x86_64`
- **Software Stack:** Python `3.12.3`, PyTorch `2.15.0+cu132`, NumPy `2.5.5`, SciPy `1.18.1`
- **Reference Integrator:** SciPy `DOP853` (`rtol=1e-10`, `atol=1e-12`)

## Quick Verification (Standalone, CPU-Ready)

All reported per-run counts (267 completed runs), per-benchmark medians, runtime speedups, and Holm-Bonferroni statistical comparisons can be independently verified directly from `results/processed/*.csv` using only `numpy`, `pandas`, and `scipy`:

```bash
pip install -r requirements.txt
python3 verify_reproducibility.py
```

## Re-Running GPU Training from Scratch (Dependency Notice)

The core scripts (`models.py`, `runner.py`, `run_exp2.py`, and `analyze_and_plot_exp2.py`) are preserved verbatim from the experiment directory. They import baseline models, benchmark ODE definitions, reference integrators, and plotting utilities from the companion sibling directory `../new-paper-implementation` (`src.*`), which holds the shared baseline implementation:

- `src.benchmarks.{systems, reference}`
- `src.models.{features, pinn, integrated, integrators}`
- `src.physics.operators`
- `src.quantum.{encoding, unitary}`
- `src.losses.pinn_losses`
- `src.evaluation.metrics`
- `src.training.{io, runner, track2_runner}`
- `src.visualization.style`

Large binary checkpoints (`checkpoint.pt`, ~22 MB) and dense per-step raw trajectory CSVs (`predictions.csv`, `reference_solution.csv`, ~276 MB) from `results/raw/` are excluded from this repository to keep it lightweight for GitHub upload. To execute fresh GPU runs once `../new-paper-implementation` is present alongside this folder:

```bash
python3 run_exp2.py --suite exp2_track1 --device cuda:0
python3 run_exp2.py --suite exp2_smib_fault --device cuda:0
python3 run_exp2.py --suite exp2_track2 --device cuda:0
python3 analyze_and_plot_exp2.py
```

## Notes on Benchmark Windows

- **`exp2_track1`:** 9 systems x 5 models x 3 seeds (`135` runs), parameter-matched to `M01` (width 64, depth 4; 12,568-12,967 parameters).
- **`exp2_smib_fault`:** `smib_kundur_fault` (fault-on at $t = 0.20\;\text{s}$, clearing at $t = 0.35\;\text{s}$, training/interpolation on $[0.0, 3.0]\;\text{s}$, extrapolation on $(3.0, 6.0]\;\text{s}$) x 4 models x 3 seeds (`12` runs; 12,516-12,738 parameters). Note that in `analyze_and_plot_exp2.py` line 294, the vertical dotted marker at $t = 1.0\;\text{s}$ in Figure 2A-B is a cosmetic plotting annotation; the actual training/evaluation split in `configs/exp2_smib_fault.yaml` is `[0.0, 3.0]` s vs. `(3.0, 6.0]` s.
- **`exp2_track2`:** 8 systems x 5 pure physics-informed vector fields x 3 seeds (`120` runs; zero trajectory labels; 4,944-6,067 parameters).
