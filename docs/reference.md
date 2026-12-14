# API Reference

The package is imported as `task_exchangeable_inference`. The top-level names are `ExchangeabilityKernel`, `ExchangeabilityModel`, `ExchangeableInference` and `TaskRepository`; `Task`, `BiasCorrector` and `ExchangeabilityDiagnostic` are imported from their modules.

### `ExchangeabilityKernel`

Kernel Mean Matching weights for past samples. Methods: `fit()`, `pairwise_matrix()`, `score()`, `task_weights()`.

### `ExchangeabilityModel`

A permutation test on the feature distributions. Methods: `is_exchangeable()`, `pairwise_exchangeability()`. `is_exchangeable` returns `True` when no significant difference is found.

### `ExchangeableInference`

Methods: `fit(synthetic_X, synthetic_y, historic_tasks=None)`, `predict_interval(X_new, confidence=0.95)`.

### `TaskRepository`

Methods: `add_task()`, `get_tasks()`, `pool_features()`, `pool_targets()`, `sample_historic()`.
