import numpy as np

def sigmoid(x):
    """
    Computes the standard logistic sigmoid function using NumPy.
    
    Args:
        x (numpy.ndarray or scalar): The input value(s).

    Returns:
        numpy.ndarray or scalar: The output value(s) mapped to the range (0, 1).
    """
    x = np.asarray(x, dtype=float)
    return 1 / (1 + np.exp(-x))