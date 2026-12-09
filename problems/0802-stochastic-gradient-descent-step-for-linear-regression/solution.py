import numpy as np

def sgd_update(X: np.ndarray, y: np.ndarray, weights: np.ndarray, learning_rate: float, n_iter: int) -> list:
    """
    Perform n_iter steps of stochastic gradient descent on a linear regression
    model with MSE loss, cycling through samples in order.

    Returns the final weight vector as a Python list.
    """
    m = X.shape[0]
    for i in range(n_iter):
        idx = i % m
        X_i = X[idx]
        y_i = y[idx]
        error = X_i @ weights - y_i
        gradient = 2 * error * X_i
        weights -= learning_rate * gradient
    return weights.tolist()
