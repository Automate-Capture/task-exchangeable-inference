#!/usr/bin/env python3
"""README figures for task-exchangeable-inference. Run: python3 figures.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figkit import Fig  # noqa: E402

OUT = Path(__file__).resolve().parent.parent


def pipeline() -> Fig:
    """Historic tasks, re-weighted to resemble the synthetic data, give an interval."""
    f = Fig(
        830, 348,
        "A set of past tasks and one synthetic dataset go in. The kernel gives each past "
        "sample a weight so that the weighted past features look like the synthetic "
        "features. A ridge regression is fitted to the weighted past data and the synthetic "
        "data, the average weighted residual is subtracted as a bias correction, and "
        "predictions get an interval of plus or minus a quantile of the absolute residuals.",
    )
    f.tag(24, 22, "From past tasks and synthetic data to an interval")
    f.box(24, 44, 168, 52, "Past tasks", "earlier (X, y) data", id="h")
    f.box(24, 114, 168, 52, "Synthetic data", "the (X, y) at hand", id="s")
    f.box(250, 56, 160, 98, "Weight", "ExchangeabilityKernel", kind="accent", id="w")
    f.box(468, 56, 160, 98, "Fit and correct", "ExchangeableInference", id="e")
    f.box(686, 56, 120, 98, "Interval", "prediction ± q", id="i")
    f.link("h", "w", b_at=0.25)
    f.link("s", "w", b_at=0.75)
    f.link("w", "e")
    f.link("e", "i")
    notes = [
        (250, 160, "Each past sample gets a weight so the weighted past features resemble the synthetic ones."),
        (468, 160, "Ridge regression on weighted past data plus synthetic data, minus the average weighted residual."),
        (686, 120, "q is a quantile of the absolute residuals."),
    ]
    for x, w, n in notes:
        f.text(x + w / 2, 176, n, "note", "middle", width=w + 14)
    f.box(24, 252, 386, 48, "Optional check: ExchangeabilityModel",
          "permutation test on whether the two sets of features look alike", kind="ghost", id="chk")
    f.text(24, 336, "Weights decide how much each past sample counts; the interval comes from the residuals.", "say")
    return f


if __name__ == "__main__":
    print(pipeline().save(OUT / "pipeline"))
