"""
Step 3.6: Uncertainty-Calibrated Translation Evaluation via Split Conformal Prediction (2024)
Generates distribution-free calibrated prediction intervals [L(x), U(x)] with
finite-sample marginal coverage guarantee >= 1 - alpha across Semantic Fidelity,
Cultural Preservation, Linguistic Fluency, and Pragmatic Consistency.
"""

import numpy as np
from typing import Dict, Tuple


class SplitConformalCalibrator:
    """Split Conformal Prediction calibrator for multi-dimensional translation quality."""

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q_hat: np.ndarray = None

    def calibrate(self, y_cal_true: np.ndarray, y_cal_pred: np.ndarray) -> np.ndarray:
        """
        Computes non-conformity quantiles q_hat on held-out calibration set.
        Args:
            y_cal_true: [N_cal, 4] ground-truth scores
            y_cal_pred: [N_cal, 4] predicted scores from HG-UCTO
        """
        n = y_cal_true.shape[0]
        nonconformity_scores = np.abs(y_cal_true - y_cal_pred)
        quantile_level = np.ceil((n + 1) * (1.0 - self.alpha)) / n
        quantile_level = min(1.0, max(0.0, quantile_level))
        self.q_hat = np.quantile(nonconformity_scores, quantile_level, axis=0)
        return self.q_hat

    def predict_intervals(
        self,
        y_test_pred: np.ndarray,
        conflict_severity: np.ndarray = None
    ) -> Dict[str, np.ndarray]:
        """
        Generates calibrated lower/upper intervals and adaptive uncertainty scores.
        """
        if self.q_hat is None:
            raise RuntimeError("Calibrator must be fitted using .calibrate() before inference.")

        # Optionally scale interval width slightly by CAG-RR conflict severity
        scale = 1.0 if conflict_severity is None else (1.0 + 0.25 * conflict_severity[:, None])
        half_width = self.q_hat[None, :] * scale

        lower = np.clip(y_test_pred - half_width, 0.0, 1.0)
        upper = np.clip(y_test_pred + half_width, 0.0, 1.0)
        interval_width = upper - lower

        return {
            "point_pred": y_test_pred,
            "lower_bound": lower,
            "upper_bound": upper,
            "uncertainty_width": interval_width,
            "mean_uncertainty": interval_width.mean(axis=1)
        }

    @staticmethod
    def evaluate_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
        """Computes empirical marginal coverage across test predictions."""
        inside = (y_true >= lower) & (y_true <= upper)
        return float(np.mean(inside))
