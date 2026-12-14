# Task Exchange

Task Exchange fits a regression model on a synthetic dataset plus earlier datasets (tasks) that it re-weights to look like the synthetic one, and returns each prediction with an interval around it.

Kernel Mean Matching gives each past sample a weight so the weighted past features resemble the synthetic features. A ridge regression is fitted to the weighted past data and the synthetic data, the mean weighted residual is subtracted as a bias correction, and the interval is the prediction plus or minus a quantile of absolute residuals. A separate permutation test (maximum mean discrepancy) asks whether the new features differ detectably from the past ones.

It is an experimental implementation, installed from source. It has been exercised by 41 test functions and a built-in demo, both on data the code generates itself; it has not been tried on real synthetic data.

!!! warning "What the intervals are and are not"
    The interval is the prediction plus or minus a quantile of absolute residuals measured on the data the model was fitted on, with no held-out calibration set. It can be narrower than its stated level, and no coverage is measured in the repository. The weights match features `X` only, and `ExchangeabilityModel.is_exchangeable` returns `True` whenever its permutation test finds no significant feature difference. `run_diagnostics=True` computes a check that is discarded, and `InferenceResult.diagnostic_mmd` is always `0.0`.

## Quick Start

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

See [Installation](getting-started/installation.md), the [Quick Start guide](getting-started/quick-start.md) or the [API Reference](reference.md).
