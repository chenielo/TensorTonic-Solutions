import numpy as np

def feed_forward(x: np.ndarray, W1: np.ndarray, b1: np.ndarray,
                 W2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """
    Returns the position-wise feed-forward output.
    """
    x = np.asarray(x, dtype=np.float64)
    hidden = np.maximum(0, x@W1+b1)
    return hidden@W2+b2