"""Adaptive Conformal Inference (ACI) wrapper for distribution-shift resilience."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.valuation_engine import CQRValuationEngine


class AdaptiveConformalWrapper:
    """Online Adaptive Conformal Inference (Gibbs & Candès) wrapper around CQRValuationEngine.

    Dynamically adjusts the miscoverage level `alpha_t` in response to observed
    prediction-interval misses on a sequential market stream, preserving target
    coverage during out-of-sample liquidity shocks and volatility regime shifts.
    """

    def __init__(self, engine: CQRValuationEngine) -> None:
        self.engine: CQRValuationEngine = engine

    def _resolve_confidence_level(self, target_alpha: float) -> float:
        """Match `1 - target_alpha` to a calibrated confidence level on the engine."""
        desired_cl = 1.0 - target_alpha
        for cl in self.engine.confidence_levels:
            if np.isclose(cl, desired_cl, atol=1e-6):
                return cl
        raise ValueError(
            f"Target confidence level {desired_cl:.4f} is not calibrated on engine "
            f"(available: {self.engine.confidence_levels})."
        )

    def predict_stream_adaptive(
        self,
        X_stream: pd.DataFrame,
        y_stream: pd.Series | np.ndarray,
        target_alpha: float = 0.10,
        gamma: float = 0.05,
    ) -> pd.DataFrame:
        """Run sequential Adaptive Conformal Inference on an incoming bond stream.

        Args:
            X_stream: Feature DataFrame ordered in observation sequence.
            y_stream: Observed clean prices corresponding row-by-row to X_stream.
            target_alpha: Long-run target miscoverage rate (e.g. 0.10 for 90% coverage).
            gamma: Learning rate for online `alpha_t` updates.

        Returns:
            DataFrame with `point_estimate`, `lower_adaptive`, `upper_adaptive`,
            `alpha_t`, `covered`, and `rolling_coverage_50`.
        """
        if not (0.0 < target_alpha < 1.0):
            raise ValueError(f"target_alpha must be in (0, 1), got {target_alpha}.")
        if gamma <= 0.0:
            raise ValueError(f"gamma must be positive, got {gamma}.")

        y_arr = np.asarray(y_stream, dtype=np.float64)
        n_stream = len(X_stream)
        if n_stream == 0:
            raise ValueError("X_stream must be non-empty.")
        if y_arr.shape[0] != n_stream:
            raise ValueError("X_stream and y_stream must have the same length.")

        cl = self._resolve_confidence_level(target_alpha)
        cal_scores = self.engine.get_calibration_scores(confidence_level=cl)
        n_cal = cal_scores.shape[0]

        point_raw, lower_raw_map, upper_raw_map = self.engine.predict_raw(X_stream)
        lower_raw = lower_raw_map[cl]
        upper_raw = upper_raw_map[cl]

        point_out = np.empty(n_stream, dtype=np.float64)
        lower_out = np.empty(n_stream, dtype=np.float64)
        upper_out = np.empty(n_stream, dtype=np.float64)
        alpha_out = np.empty(n_stream, dtype=np.float64)
        covered_out = np.empty(n_stream, dtype=bool)

        alpha_t = float(target_alpha)
        for t in range(n_stream):
            q_prob = float(np.clip(1.0 - alpha_t, 0.01, 0.99))
            q_level = min(1.0, float(np.ceil((n_cal + 1) * q_prob)) / n_cal)
            q_t = float(np.quantile(cal_scores, q_level, method="higher"))

            l_raw = float(lower_raw[t] - q_t)
            p_raw = float(point_raw[t])
            u_raw = float(upper_raw[t] + q_t)

            # Enforce strict monotonicity: lower <= point_estimate <= upper
            l_t, p_t, u_t = sorted((l_raw, p_raw, u_raw))

            y_t = float(y_arr[t])
            is_covered = bool(l_t <= y_t <= u_t)
            err_t = 0.0 if is_covered else 1.0

            point_out[t] = p_t
            lower_out[t] = l_t
            upper_out[t] = u_t
            alpha_out[t] = alpha_t
            covered_out[t] = is_covered

            alpha_t = float(
                np.clip(alpha_t + gamma * (target_alpha - err_t), 0.005, 0.50)
            )

        rolling_cov = (
            pd.Series(covered_out, index=X_stream.index, dtype=np.float64)
            .rolling(window=50, min_periods=1)
            .mean()
        )

        return pd.DataFrame(
            {
                "point_estimate": point_out,
                "lower_adaptive": lower_out,
                "upper_adaptive": upper_out,
                "alpha_t": alpha_out,
                "covered": covered_out,
                "rolling_coverage_50": rolling_cov,
            },
            index=X_stream.index,
        )
