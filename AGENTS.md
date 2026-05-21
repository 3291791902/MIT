# Repository Guidelines

## Project Structure & Module Organization

This repository is a Python project for magnetic induction tomography workflows.
`MIT_Forward/` contains the forward solver, field/current distributions,
verification helpers, and visualization utilities. The main forward API is
`MIT_Forward/solver.py`, with an executable example in
`MIT_Forward/examples/run_forward_uniform_A.py`. `gendata/` builds datasets on
top of the forward solver; use `gendata/generator.py` for reusable generation
logic and `gendata/convert_forward_to_training.py` for raw-to-training
conversion. `MIT_Inverse/FCNN.py` contains the FCNN architecture, and
`MIT_Inverse/train.py` is the generic inverse-model training CLI. Regression
coverage lives in `tests/test_regressions.py`. Generated outputs, checkpoints,
plots, and HTML visualizations are ignored under `outputs/`,
`MIT_Forward/outputs/`, and `gendata/outputs/`.

## Build, Test, and Development Commands

Install the runtime dependencies in your active environment:

```powershell
pip install torch numpy matplotlib plotly
```

Run the regression suite:

```powershell
python -m unittest discover -s tests
```

Run a fast forward-solver smoke test:

```powershell
python MIT_Forward/examples/run_forward_uniform_A.py --device cpu --epochs 1 --no-html --quad-order 1 --radial-samples 5 --angle-samples 4 --viz-grid 5 --secondary-viz-grid 3
```

Generate a small dataset smoke sample:

```powershell
python gendata/example.py --device cpu --epochs 1 --conductivities 1000 --grid-size 4 4 4 --hidden-width 8 --hidden-depth 1 --batch-inside 8 --batch-boundary 8 --quad-order 1 --quiet
```

## Coding Style & Naming Conventions

Use 4-space indentation and standard Python naming: `snake_case` for functions,
variables, and modules; `PascalCase` for classes such as `EddyCurrentSolver` and
`SigmaDistribution`. Keep tensor units explicit in variable names or metadata
when possible, following the existing `_m`, `_T`, and `_hz` patterns. Prefer
small validation checks near public API boundaries and raise `ValueError` or
`TypeError` with actionable messages.

## Testing Guidelines

Tests use Python `unittest` and should be added to `tests/test_regressions.py`
or split into new `test_*.py` files under `tests/`. Name tests after the
behavior being protected, for example
`test_solver_rejects_empty_conductor_mask`. Keep smoke tests CPU-friendly and
use tiny grids, `n_epochs_psi=0` or `--epochs 1`, and temporary directories for
generated files.

## Commit & Pull Request Guidelines

Recent history uses short messages such as `chore: ...`, `update: ...`, and
brief Chinese descriptions. Prefer concise, imperative commits with an optional
scope, for example `fix: validate sensor directions` or
`chore: ignore generated outputs`. Pull requests should describe the numerical
or data-format impact, list the commands run, link related issues, and include
screenshots only when visualization output changes.

## Security & Configuration Tips

Do not commit generated `.pt`, `.pth`, `.png`, or `.html` files. Keep local IDE
settings in `.vscode/` untracked. Use `--device cpu` for reproducible smoke
runs unless GPU behavior is specifically under review.
