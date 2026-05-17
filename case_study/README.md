# Convection FP Precision vs Optimizer Case Study

This folder adds an isolated experiment layer on top of `miniHuiHui/PINN_FP64`
without modifying the original reproduction scripts. The case study keeps the
vanilla PINN architecture fixed and varies:

- `beta`: `30`, `50`
- precision: `fp32`, `fp64`
- optimizer: `lbfgs`, `adam`, `soap`

The goal is to separate two hypotheses:

- Xu-style precision sensitivity in PyTorch L-BFGS, especially around
  `tolerance_change`.
- Wang-style optimizer sensitivity driven by gradient misalignment across PDE,
  boundary, and initial-condition loss terms.

## Main Entrypoint

```powershell
python case_study\convection_factorial.py `
  --beta 30 `
  --precision fp64 `
  --optimizer lbfgs `
  --seed 0 `
  --steps 50000 `
  --grid-size 401 `
  --test-grid-size 101 `
  --tolerance-change 1e-10 `
  --tolerance-grad 1e-8 `
  --log-every 1000 `
  --device cuda:0 `
  --outdir results\convection_case_study
```

Every run writes:

- `config.json`
- `metrics.csv`
- `metrics.jsonl`
- `summary.json`
- `final_predictions.npz`
- `pred.png`, `exact.png`, `error.png`
- `model.pt`

## Smoke Tests

Use tiny CPU runs to verify the plumbing before launching GPU jobs:

```powershell
python case_study\convection_factorial.py --beta 30 --precision fp32 --optimizer adam --steps 2 --grid-size 7 --test-grid-size 7 --log-every 1 --device cpu --outdir results\smoke
python case_study\convection_factorial.py --beta 30 --precision fp64 --optimizer lbfgs --steps 2 --grid-size 7 --test-grid-size 7 --log-every 1 --device cpu --outdir results\smoke
python case_study\convection_factorial.py --beta 30 --precision fp32 --optimizer soap --steps 3 --grid-size 7 --test-grid-size 7 --log-every 1 --device cpu --outdir results\smoke
python case_study\analyze_convection_runs.py --root results\smoke
```

## Windows RTX 5080 GPU Setup

The local Windows machine has an RTX 5080, but the current shared Python
environment may still be CPU-only. Check first:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda); print(torch.cuda.get_arch_list() if torch.cuda.is_available() else [])"
```

For RTX 50-series Blackwell GPUs, use a PyTorch build with CUDA 12.8 or newer.
For example:

```powershell
python -m venv .venv-cu128
.\.venv-cu128\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_capability(0)); print(torch.cuda.get_arch_list())"
```

The expected capability for RTX 5080 is Blackwell `sm_120`, reported by PyTorch
as device capability `(12, 0)`. If the installed wheel only lists older archs
such as `sm_90`, reinstall with a CUDA 12.8+ wheel.

## Main Factorial Grid

Run this grid for the primary comparison:

```powershell
foreach ($beta in 30,50) {
  foreach ($precision in "fp32","fp64") {
    foreach ($optimizer in "lbfgs","adam","soap") {
      foreach ($seed in 0,1,2) {
        python case_study\convection_factorial.py `
          --beta $beta `
          --precision $precision `
          --optimizer $optimizer `
          --seed $seed `
          --steps 50000 `
          --grid-size 401 `
          --test-grid-size 101 `
          --log-every 1000 `
          --device cuda:0 `
          --outdir results\convection_case_study
      }
    }
  }
}
```

## L-BFGS Tolerance Probe

Only run this after the sanity runs show a meaningful FP32/FP64 separation:

```powershell
foreach ($beta in 30,50) {
  foreach ($seed in 0,1,2) {
    foreach ($tc in 1e-12,1e-10,1e-9,1e-7,1e-5) {
      python case_study\convection_factorial.py `
        --beta $beta `
        --precision fp32 `
        --optimizer lbfgs `
        --seed $seed `
        --steps 50000 `
        --grid-size 401 `
        --test-grid-size 101 `
        --tolerance-change $tc `
        --tolerance-grad 1e-8 `
        --log-every 1000 `
        --device cuda:0 `
        --outdir results\convection_tolerance_probe
    }
  }
}
```

## Aggregation

```powershell
python case_study\analyze_convection_runs.py --root results\convection_case_study
python case_study\analyze_convection_runs.py --root results\convection_tolerance_probe
```

The analysis script writes a summary table and four diagnostic plots:

- `summary.csv`
- `final_error_by_condition.png`
- `alignment_vs_error.png`
- `tolerance_sweep.png`
- `loss_error_phase_curves.png`
