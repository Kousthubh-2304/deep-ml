import numpy as np

def partitioned_inverse(M, k):
    M = np.asarray(M, dtype=float)
    E = M[:k, :k]
    F = M[:k, k:]
    G = M[k:, :k]
    H = M[k:, k:]
    E_inv = np.linalg.inv(E)
    S = H - G @ E_inv @ F
    S_inv = np.linalg.inv(S)
    top_left = E_inv + E_inv @ F @ S_inv @ G @ E_inv
    top_right = -E_inv @ F @ S_inv
    bottom_left = -S_inv @ G @ E_inv
    bottom_right = S_inv

    return np.block([[top_left, top_right],[bottom_left, bottom_right]])

def block_slogdet(M, k):
    M = np.asarray(M, dtype=float)
    E = M[:k, :k]
    F = M[:k, k:]
    G = M[k:, :k]
    H = M[k:, k:]
    S = H - G @ np.linalg.solve(E, F)
    sign_E, logdet_E = np.linalg.slogdet(E)
    sign_S, logdet_S = np.linalg.slogdet(S)
    return sign_E * sign_S, logdet_E + logdet_S

def bordered_inverse(A_inv, b, c):
    A_inv = np.asarray(A_inv, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1, 1)
    c = float(c)
    A_inv_b = A_inv @ b
    s = c - (b.T @ A_inv_b).item()
    if np.isclose(s, 0):
        raise ValueError("Bordered matrix is singular")

    top_left = A_inv + (A_inv_b @ A_inv_b.T) / s
    top_right = -A_inv_b / s
    bottom_left = -A_inv_b.T / s
    bottom_right = np.array([[1.0 / s]])
    return np.block([[top_left, top_right],[bottom_left, bottom_right]])

