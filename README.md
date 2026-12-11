# Task Exchange

Task Exchange fits a regression model on a synthetic dataset plus earlier datasets that it re-weights to look like the synthetic one, and returns each prediction with an interval around it.

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![Docs](https://img.shields.io/badge/docs-online-blue.svg)](https://automate-capture.github.io/task-exchangeable-inference/)

**Status:** an experimental implementation, installed from source, not published to PyPI. It has been exercised by the 41 test functions in `tests/test_exchangeability.py` and by the built-in `demo` command, both on data the code generates itself. It has not been tried on real synthetic data, and it records no coverage or accuracy results; the paper in `paper/` says it reports none. Read [What the intervals are and are not](#what-the-intervals-are-and-are-not) before relying on them.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/pipeline-dark.svg">
    <img src="docs/assets/figures/pipeline-light.svg" alt="A set of past tasks and one synthetic dataset go in. The kernel gives each past sample a weight so that the weighted past features look like the synthetic features. A ridge regression is fitted to the weighted past data and the synthetic data, the average weighted residual is subtracted as a bias correction, and predictions get an interval of plus or minus a quantile of the absolute residuals." width="820">
  </picture>
</p>

## The idea

Synthetic data (rows made by a generator or a model, not collected from the world) is cheap, but a model fitted on it can be biased, and its error bars can be wrong. You may also have *tasks* from the past: earlier datasets with the same kind of features and targets, for which you did collect real values.

The package leans on the idea of *task exchangeability*: the datasets are treated as interchangeable draws from one family, so what held for the past tasks is a fair guide to the new one. In plain terms, shuffling the order of the datasets would change nothing, which is only believable if the new dataset looks like the old ones. Two parts of the code work on that:

1. **Weighting.** Kernel Mean Matching gives each past sample a weight, so the weighted past features resemble the features of the synthetic data.
2. **Correction.** The weighted past data and the synthetic data are fitted together. The average weighted error on the past data is subtracted from the predictions as a bias correction.

The interval around a prediction is its value plus or minus a quantile of the absolute residuals (the gaps between the fitted values and the known targets), the usual construction in *conformal prediction*.

A separate test, `ExchangeabilityModel`, asks whether the feature distribution of the new data differs detectably from the past data (a permutation test on a statistic called maximum mean discrepancy).

## Install

```bash
pip install git+https://github.com/Automate-Capture/task-exchangeable-inference.git
pip install scikit-learn scipy pandas
```

Python 3.10 or later. The distribution is named `task-exchangeable-inference`; the Python package you import is **`task_exchangeable_inference`**. The second line is needed because `pyproject.toml` declares only `numpy`, while the code also imports `scikit-learn` and `scipy`, and the CSV commands of the command-line tool import `pandas`.

To work on it locally:

```bash
git clone https://github.com/Automate-Capture/task-exchangeable-inference.git
cd task-exchangeable-inference
pip install -e ".[dev]" scikit-learn scipy pandas
pytest -q
```

## Try it

```python
import numpy as np
from task_exchangeable_inference import ExchangeableInference, TaskRepository

rng = np.random.default_rng(0)
beta = np.array([1.0, -0.5, 0.3])

def make(n):
    X = rng.standard_normal((n, 3))
    return X, X @ beta + rng.normal(0, 0.5, n)

# Earlier tasks, with known targets
repo = TaskRepository()
for _ in range(5):
    repo.add_task(*make(50))

# The synthetic dataset to learn from
X_synth, y_synth = make(50)

engine = ExchangeableInference()
engine.fit(X_synth, y_synth, historic_tasks=repo.get_tasks())

result = engine.predict_interval(rng.standard_normal((5, 3)), confidence=0.95)
print(result.prediction)
print(result.lower, result.upper)
print(result.bias_correction, result.conformal_quantile)
```

`predict_interval` returns an `InferenceResult` with `prediction`, `lower`, `upper`, `confidence`, `conformal_quantile`, `bias_correction` and `diagnostic_mmd`. The estimator is scikit-learn's `Ridge` unless you pass `estimator=` any object with `fit(X, y, sample_weight=...)` and `predict`.

If you leave out `historic_tasks`, `fit` skips the weighting and the bias correction and fits a plain ridge regression to the synthetic data alone.

The package also has a small command-line tool in `cli.py`; it is not installed as a command, so run it as a module. `demo` generates its own tasks, runs the exchangeability test and prints intervals:

```bash
python -m task_exchangeable_inference.cli demo --n-tasks 5 --n-samples 50
python -m task_exchangeable_inference.cli test --data-dir tasks/ --synthetic synthetic.csv
python -m task_exchangeable_inference.cli run  --data-dir tasks/ --synthetic synthetic.csv
```

`--data-dir` holds one CSV per past task, and every file needs a target column (`y` by default, set with `--target-col`).

## What the intervals are and are not

These points come from reading `inference.py` and `utils.py`.

- **The residuals are measured on the training data.** The conformal quantile is taken from the gaps between the fitted values and the targets the model was fitted on, with no held-out calibration set. In-sample gaps tend to be smaller than the errors on new data, so the intervals can be narrower than their stated level. The docstrings describe finite-sample coverage guarantees; the code does not set up the held-out split such a guarantee needs, and no coverage is measured in the repository.
- **The weights only match features.** Kernel Mean Matching sees the features `X`, not the targets `y`. It cannot correct for a difference in how `y` depends on `X` between past and new data.
- **"Exchangeable" means "not rejected".** `ExchangeabilityModel.is_exchangeable` returns `True` when its permutation test finds no significant difference in the features (`p >= alpha`). A small sample passes easily.
- **The diagnostic is not wired into the result.** `run_diagnostics=True` computes a feature-mismatch check during `fit` and discards it; `InferenceResult.diagnostic_mmd` is always `0.0`. Use `ExchangeabilityDiagnostic.check` yourself to read the check.

## Modules

All under `src/task_exchangeable_inference/`.

| Module | Description |
|--------|-------------|
| `inference` | `ExchangeableInference`: weights, fits, corrects, and returns `InferenceResult` intervals. |
| `kernel` | `ExchangeabilityKernel`: Kernel Mean Matching weights for past samples (`score`, `task_weights`). |
| `bias_correction` | `BiasCorrector`: subtracts the mean weighted residual. |
| `exchangeability` | `ExchangeabilityModel`: permutation test on the feature distributions; `pairwise_exchangeability` for several tasks. |
| `diagnostics` | `ExchangeabilityDiagnostic`: weighted feature-mismatch check with warning and error thresholds. |
| `repository` | `Task` (an `X`, `y` pair) and `TaskRepository` (store and sample past tasks). |
| `cli` | Command-line interface (`run`, `test`, `demo`). |
| `utils` | RBF kernel, Kernel Mean Matching solver, conformal quantile, squared maximum mean discrepancy. |

## Documentation and paper

- [Documentation site](https://automate-capture.github.io/task-exchangeable-inference/)
- The repository's own write-up, "Valid Inference with Synthetic Data via Task Exchangeability" (Young, 2026), is in [`paper/`](paper/) as [LaTeX source](paper/main.tex) and [PDF](paper/Task-Exchange-Young2026.pdf). It describes this package (under the working name `exchangelib`) and states that no empirical benchmarks are reported. The repository does not name an earlier paper that this code implements.
- The figure is rebuilt by `docs/assets/figures/src/figures.py`.

## Licence

[MIT](LICENSE) © Andrew Young / Automate Capture Research

This is an experimental implementation produced by an autonomous research pipeline. Published code alone does not establish independent reproduction or production readiness.
