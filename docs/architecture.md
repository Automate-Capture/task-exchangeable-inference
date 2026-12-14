# Architecture

Past tasks and one synthetic dataset go in. The kernel weights the past samples, a ridge regression is fitted to the weighted past data and the synthetic data, a bias correction is subtracted, and predictions get an interval.

```mermaid
flowchart LR
    A["Repository of past tasks"]
    C["Kernel Mean Matching weights"]
    D["Weighted ridge fit"]
    E["Bias correction"]
    F["Interval from residual quantile"]
    A --> C
    C --> D
    D --> E
    E --> F
```

`ExchangeabilityModel` (a permutation test on the features) and `ExchangeabilityDiagnostic` (a weighted feature-mismatch check) are separate from this path. The test is run by the command-line `test` and `demo` commands; the diagnostic's result is discarded inside `fit`.

## Modules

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
