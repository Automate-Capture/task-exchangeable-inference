# Research Background

The repository's write-up, "Valid Inference with Synthetic Data via Task Exchangeability", is in `paper/` as LaTeX source and PDF. It describes this package and reports no empirical benchmarks. This repository does not name an earlier paper that the code implements.

## Problem

Data made by a generator or a model (synthetic data) is cheap, but a model fitted on it can be biased and its error bars wrong. Earlier datasets with the same kind of features and targets and known values may be available. Treating those datasets as interchangeable draws from one family (task exchangeability) would make them a guide to the new one, which is believable only if the new dataset looks like the old ones.

## What the code does

1. Kernel Mean Matching weights the past samples so their weighted features resemble the synthetic features.
2. A ridge regression is fitted to the weighted past data and the synthetic data. The mean weighted residual on the past data is subtracted from predictions.
3. The interval around a prediction is its value plus or minus a quantile of absolute residuals, the usual construction in conformal prediction. Here the residuals come from the training data, so no coverage guarantee follows.
4. A separate permutation test on maximum mean discrepancy asks whether the new features differ detectably from the past ones.

## Not implemented

Earlier text for this page described synthetic data generation, exchangeability-aware variance estimators, causal-effect estimators, plots and a coverage-check suite. None of these is in the package.

## References

- Gretton, A., Borgwardt, K. M., Rasch, M., Schölkopf, B., Smola, A. (2006, published 2007). A Kernel Method for the Two-Sample-Problem. Advances in Neural Information Processing Systems 19, 513-520. doi:10.7551/mitpress/7503.003.0069 (maximum mean discrepancy and its two-sample test).
- Huang, J., Smola, A., Gretton, A., Borgwardt, K. M., Schölkopf, B. (2006, published 2007). Correcting Sample Selection Bias by Unlabeled Data. Advances in Neural Information Processing Systems 19, 601-608. doi:10.7551/mitpress/7503.003.0080 (Kernel Mean Matching).
