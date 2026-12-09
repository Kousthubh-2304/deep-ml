import numpy as np

def numerical_gradient_check(f, x, analytical_grad, epsilon=1e-7):
    """
    Perform numerical gradient checking using centered finite differences.
    
    Args:
        f: A function that takes a numpy array and returns a scalar
        x: numpy array, the point at which to check gradient
        analytical_grad: numpy array, the analytically computed gradient
        epsilon: float, small value for finite difference approximation
    
    Returns:
        tuple: (numerical_grad, relative_error)
    """
    # Your code here
    analytical_grad = np.asarray(analytical_grad, dtype=float)
    numerical_grad = np.zeros_like(x)
    for i in range(x.size):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus.flat[i] += epsilon
        x_minus.flat[i] -= epsilon
        numerical_grad.flat[i] = (f(x_plus)-f(x_minus))/(2*epsilon)
    numer = np.linalg.norm(numerical_grad-analytical_grad)
    denom = (np.linalg.norm(numerical_grad)+np.linalg.norm(analytical_grad))
    relative_error = numer/max(denom, 1e-15)
    return numerical_grad, relative_error