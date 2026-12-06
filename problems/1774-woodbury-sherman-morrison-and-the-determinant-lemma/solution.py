import numpy as np

def woodbury_solve(sigma_diag, X, B):
    D_inv = 1 / sigma_diag
    D_inv_X = D_inv[:, None] * X
    C = np.eye(X.shape[1]) + X.T @ D_inv_X
    if B.ndim == 1:
        return D_inv * B - D_inv_X @ np.linalg.solve(C, X.T @ (D_inv * B))
    return D_inv[:, None] * B - D_inv_X @ np.linalg.solve(C, X.T @ (D_inv[:, None] * B))

def sherman_morrison(A_inv, u, v):
    a = A_inv @ u
    b = v @ A_inv
    c = 1 + v @ a
    if np.isclose(c, 0):
        raise ValueError
    return A_inv - np.outer(a, b) / c


def logdet_rank_one_update(logdet_A, A_inv, u, v):
    c = 1 + v @ A_inv @ u
    if c <= 0:
        raise ValueError
    return logdet_A + np.log(c)
