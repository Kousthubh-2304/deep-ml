import numpy as np

def cholesky_decomposition(A):
    """
    Perform Cholesky decomposition on a symmetric positive-definite matrix.
    
    Args:
        A: A symmetric positive-definite matrix (2D list or numpy array)
    
    Returns:
        L: Lower triangular matrix such that A = L @ L.T as a 2D list,
           or -1 if decomposition is not possible
    """
    # Your code here
    A = np.array(A, dtype=float)
    n = len(A)
    L = np.zeros_like(A)

    if not np.allclose(A, A.T):
        return -1
    try:
        for i in range(n):
            for j in range(i + 1):
                s = np.dot(L[i, :j], L[j, :j])
                if i == j:
                    x = A[i, i] - s
                    if x <= 0:
                        return -1
                    L[i, j] = np.sqrt(x)
                else:
                    L[i, j] = (A[i, j] - s) / L[j, j]
    except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
        return -1
    return L
