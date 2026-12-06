import numpy as np

def min_norm_solution(A, b):
    return A.T @ np.linalg.solve(A @ A.T, b)


def min_norm_via_kkt(A, b):
    m, n = A.shape
    K = np.block([
        [2 * np.eye(n), A.T],
        [A, np.zeros((m, m))]
    ])
    rhs = np.concatenate([np.zeros(n), b])
    sol = np.linalg.solve(K, rhs)
    return sol[:n], sol[n:]


def min_norm_from_particular(A, x_p):
    return A.T @ np.linalg.solve(A @ A.T, A @ x_p)