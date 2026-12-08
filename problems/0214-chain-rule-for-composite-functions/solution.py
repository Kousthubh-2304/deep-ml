import numpy as np

def compute_chain_rule_gradient(functions: list[str], x: float) -> float:
    """
    Compute derivative of composite functions using chain rule.
    
    Args:
        functions: List of function names (applied right to left)
                  Available: 'square', 'sin', 'exp', 'log'
        x: Point at which to evaluate derivative
    
    Returns:
        Derivative value at x
    
    Example:
        ['sin', 'square'] represents sin(x²)
        ['exp', 'sin', 'square'] represents exp(sin(x²))
    """
    # Your code here
    value = x
    derivative = 1.0
    for func in reversed(functions):
        if func == "square":
            derivative *= 2 * value
            value = value ** 2
        elif func == "sin":
            derivative *= np.cos(value)
            value = np.sin(value)
        elif func == "exp":
            exp_value = np.exp(value)
            derivative *= exp_value
            value = exp_value
        elif func == "log":
            derivative *= 1 / value
            value = np.log(value)
    return derivative