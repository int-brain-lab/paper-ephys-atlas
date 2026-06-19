import numpy as np


def cross_entropy_error(
    y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-7,
    class_weights: np.ndarray = None,
) -> float:
    """
    y_true: 2D array of softmax one-hot encoded vectors NxC
    y_pred: 2D array of probabilities
    class_weights: optional 1D array of shape (C,) per-class weights
    return: scalar cross-entropy error
    """
    elementwise = y_true * np.log2(y_pred + epsilon)
    if class_weights is not None:
        elementwise = elementwise * class_weights[np.newaxis, :]
    return -np.sum(elementwise) / y_true.shape[0]


def hierarchical_cross_entropy_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    agg_matrix: np.ndarray,
    hierarchy_weight: float = 1.0,
    epsilon: float = 1e-7,
    class_weights: np.ndarray = None,
) -> float:
    """Weighted sum of fine-level and coarse-level cross-entropy.

    L = L_fine + hierarchy_weight * L_coarse

    Args:
        y_true: (N, C_fine) reference distribution (e.g. classifier predictions)
        y_pred: (N, C_fine) model distribution (e.g. atlas soft boundaries)
        agg_matrix: (C_fine, C_coarse) binary aggregation matrix mapping
            fine classes to coarse parent groups
        hierarchy_weight: weight for the coarse-level CE term
        epsilon: small constant to avoid log(0)
        class_weights: optional (C_fine,) per-class weights for fine-level CE

    Returns:
        scalar loss value
    """
    fine_ce = cross_entropy_error(y_true, y_pred, epsilon, class_weights)

    # aggregate to coarse level
    y_true_coarse = y_true @ agg_matrix
    y_pred_coarse = y_pred @ agg_matrix
    coarse_ce = cross_entropy_error(y_true_coarse, y_pred_coarse, epsilon)

    return fine_ce + hierarchy_weight * coarse_ce


def localising_mse(xyz_true: np.ndarray, xyz_opt: np.ndarray) -> float:
    """
    xyz_true: 2D array of true xyz coordinates, N x 3
    xyz_opt: 2D array of optimized xyz coordinates, N x 3
    return: scalar mean squared error
    """
    return np.mean(np.linalg.norm(xyz_true - xyz_opt, axis=1) ** 2)


def localising_mean_l2(xyz_true: np.ndarray, xyz_opt: np.ndarray) -> float:
    """
    xyz_true: 2D array of true xyz coordinates, N x 3
    xyz_opt: 2D array of optimized xyz coordinates, N x 3
    return: mean L2 distance across channels
    """
    return np.mean(np.linalg.norm(xyz_true - xyz_opt, axis=1))
