import numpy as np

def lr_range_finder(X, y, w0, a, b, n_steps):
    """
    Sweep learning rate from 10**a to 10**b over n_steps full-batch GD updates
    on a linear regression model (no bias). Return the list of MSE losses after
    each update.
    """
    m = X.shape[0]
    ans = []
    for k in range(n_steps):
        if n_steps == 1:
            lr = 10 ** a
        else:
            lr = 10 ** (a + ((b-a)*k)/(n_steps-1))
        errors = X @ w0 - y
        gradient = (2 / m) * (X.T @ errors)
        w0 -= lr * gradient
        predictions = X @ w0
        loss = np.mean((predictions - y) ** 2)
        ans.append(loss)
    return ans
