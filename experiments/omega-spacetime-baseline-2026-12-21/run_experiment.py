#!/usr/bin/env python3
"""
Ω-SPACETIME reproducible baseline experiment.
Dependencies: Python 3.10+, numpy, pandas.
Seed: 20261221.
This is a synthetic recovery test, NOT evidence that physical spacetime emerges.
"""
import numpy as np
import pandas as pd

SEED = 20261221
rng = np.random.default_rng(SEED)

def comparable_fraction(points):
    """Fraction of unordered event pairs related by the Minkowski causal criterion."""
    t = points[:, 0]
    x = points[:, 1:]
    dt = np.abs(t[:, None] - t[None, :])
    dx = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    upper = np.triu(np.ones((len(points), len(points)), dtype=bool), 1)
    return float(np.mean(dt[upper] >= dx[upper]))

def estimate_dimension(p, dims, means):
    # Invert the independently generated calibration curve by linear interpolation.
    return float(np.interp(p, means[::-1], dims[::-1]))

dims = np.arange(2, 7, dtype=float)
calibration = []
means = []
for d in dims.astype(int):
    values = [comparable_fraction(rng.random((500, d))) for _ in range(100)]
    means.append(float(np.mean(values)))
    calibration.append({
        "dimension": d,
        "mean_comparable_fraction": np.mean(values),
        "sd_comparable_fraction": np.std(values, ddof=1),
        "replicates": 100
    })

pd.DataFrame(calibration).to_csv("calibration.csv", index=False)

recovery = []
for d in dims.astype(int):
    estimates = []
    for _ in range(60):
        points = rng.random((350, d))
        p = comparable_fraction(points)
        estimates.append(estimate_dimension(p, dims, np.array(means)))
    recovery.append({
        "true_dimension": d,
        "mean_estimate": np.mean(estimates),
        "sd_estimate": np.std(estimates, ddof=1),
        "median_estimate": np.median(estimates),
        "min_estimate": np.min(estimates),
        "max_estimate": np.max(estimates),
        "replicates": 60
    })
pd.DataFrame(recovery).to_csv("dimension_recovery.csv", index=False)

robustness = []
for d in [2, 3, 4, 5]:
    for keep in [1.0, 0.9, 0.8, 0.7]:
        estimates = []
        for _ in range(50):
            points = rng.random((500, d))
            if keep < 1.0:
                idx = rng.choice(len(points), int(len(points) * keep), replace=False)
                points = points[idx]
            p = comparable_fraction(points)
            estimates.append(estimate_dimension(p, dims, np.array(means)))
        robustness.append({
            "true_dimension": d,
            "retained_fraction": keep,
            "mean_estimate": np.mean(estimates),
            "sd_estimate": np.std(estimates, ddof=1),
            "replicates": 50
        })
pd.DataFrame(robustness).to_csv("deletion_robustness.csv", index=False)

print("Done. Calibration, recovery and deletion-robustness CSV files written.")
