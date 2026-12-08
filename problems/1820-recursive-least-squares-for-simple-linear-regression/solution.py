import numpy as np

def online_simple_regression(xs, ys):
    results = []
    for i in range(len(xs)):
        x = np.asarray(xs[:i + 1], dtype=float)
        y = np.asarray(ys[:i + 1], dtype=float)
        mean_x = np.mean(x)
        mean_y = np.mean(y)
        denominator = np.sum((x - mean_x) ** 2)
        if denominator == 0:
            w0 = mean_y
            w1 = 0.0
        else:
            w1 = np.sum((x - mean_x) * (y - mean_y)) / denominator
            w0 = mean_y - w1 * mean_x
        results.append([w0, w1])
    return np.array(results)