"""Serializable target transformations shared by training and prediction."""
import numpy as np


def nonnegative_expm1(values):
    """Invert log1p and respect the physical lower bound of zero sales."""
    return np.maximum(0.0, np.expm1(values))
