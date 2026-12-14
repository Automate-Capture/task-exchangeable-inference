# Quick Start

The example fits on one synthetic dataset plus five earlier tasks that the code generates itself.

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

If `historic_tasks` is left out, `fit` skips the weighting and the bias correction and fits a plain ridge regression to the synthetic data alone.

## Command line

`cli.py` is not installed as a command; run it as a module. `demo` generates its own tasks:

```bash
python -m task_exchangeable_inference.cli demo --n-tasks 5 --n-samples 50
python -m task_exchangeable_inference.cli test --data-dir tasks/ --synthetic synthetic.csv
python -m task_exchangeable_inference.cli run  --data-dir tasks/ --synthetic synthetic.csv
```

`--data-dir` holds one CSV per past task, and every file needs a target column (`y` by default, set with `--target-col`).

!!! warning "What the intervals are and are not"
    The interval is the prediction plus or minus a quantile of absolute residuals measured on the data the model was fitted on, with no held-out calibration set. It can be narrower than its stated level, and no coverage is measured in the repository. The weights match features `X` only, and `ExchangeabilityModel.is_exchangeable` returns `True` whenever its permutation test finds no significant feature difference. `run_diagnostics=True` computes a check that is discarded, and `InferenceResult.diagnostic_mmd` is always `0.0`.

For the full public API, see the [API Reference](../reference.md). For how the pieces fit together, see [Architecture](../architecture.md).
