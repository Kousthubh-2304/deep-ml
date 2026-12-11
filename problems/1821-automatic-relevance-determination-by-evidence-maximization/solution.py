import numpy as np

def ard_fit(X, y, sigma2, n_iter, alpha_cap=1e8):
    n, d = X.shape
    alpha = np.ones(d)
    log_ev = []
    for _ in range(n_iter):
        S = np.linalg.inv(np.diag(alpha) + X.T @ X / sigma2)
        m = S @ (X.T @ y / sigma2)
        C = sigma2 * np.eye(n) + (X / alpha) @ X.T
        sign, logdet = np.linalg.slogdet(C)
        evidence = -0.5 * (n * np.log(2 * np.pi) + logdet + y @ np.linalg.solve(C, y))
        log_ev.append(evidence)
        gamma = np.maximum(0, 1 - alpha * np.diag(S))
        updated = gamma / np.maximum(m**2, 1e-12)
        updated[np.abs(m) < 1e-6] = alpha_cap
        alpha = np.clip(updated, 1e-12, alpha_cap)
    S = np.linalg.inv(np.diag(alpha) + X.T @ X / sigma2)
    m = S @ (X.T @ y / sigma2)
    return m, alpha, log_ev