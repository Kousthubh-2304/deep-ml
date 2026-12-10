import numpy as np
from scipy.optimize import linprog

def lad_fit(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).flatten()
    n, d = X.shape
    c = np.concatenate([np.zeros(d), np.ones(n)])
    A = np.vstack([np.hstack([X, -np.eye(n)]),np.hstack([-X, -np.eye(n)])])
    b = np.concatenate([y, -y])
    bounds = [(None, None)] * d + [(0, None)] * n
    result = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    return result.x[:d]


def huber_fit(X, y, delta, n_iter):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).flatten()
    weights = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(n_iter):
        residuals = y - X @ weights
        sample_weights = np.ones_like(residuals)
        mask = np.abs(residuals) > 0
        sample_weights[mask] = np.minimum(1.0, delta / np.abs(residuals[mask]))
        sqrt_weights = np.sqrt(sample_weights)
        weighted_X = X * sqrt_weights[:, None]
        weighted_y = y * sqrt_weights
        weights = np.linalg.lstsq(weighted_X, weighted_y, rcond=None)[0]
    return weights