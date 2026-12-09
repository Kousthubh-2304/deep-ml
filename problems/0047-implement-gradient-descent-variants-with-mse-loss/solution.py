import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    m, n = X.shape
    for _ in range(n_epochs):
        if method == 'batch':
            batches = [(0, m)]
        elif method == 'stochastic':
            batches = [(i, i + 1) for i in range(m)]
        else:
            batches = [(i, min(i + batch_size, m)) for i in range(0, m, batch_size)]

        for start, end in batches:
            X_batch = X[start:end]
            y_batch = y[start:end]
            errors = X_batch @ weights - y_batch
            gradient = (2 / (end - start)) * (X_batch.T @ errors)
            weights -= learning_rate * gradient
    return weights