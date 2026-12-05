"""Conformalized Quantile Regression (CQR) valuation engine backed by LightGBM."""

from __future__ import annotations

from typing import Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src.config import ModelConfig


class CQRValuationEngine:
    """Multi-level split CQR engine with hard quantile-crossing rearrangement."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        confidence_levels: Iterable[float] | None = None,
    ) -> None:
        self.config: ModelConfig = config if config is not None else ModelConfig()
        levels = (
            tuple(confidence_levels)
            if confidence_levels is not None
            else self.config.confidence_levels
        )
        if not levels:
            raise ValueError("confidence_levels must be non-empty.")
        for cl in levels:
            if not (0.0 < float(cl) < 1.0):
                raise ValueError(f"Confidence level must be in (0, 1), got {cl}.")
        self.confidence_levels: tuple[float, ...] = tuple(sorted({float(c) for c in levels}))

        self._preprocessor: ColumnTransformer | None = None
        self._numeric_features: list[str] = []
        self._categorical_features: list[str] = []
        self._median_model: lgb.LGBMRegressor | None = None
        self._quantile_models: dict[float, tuple[lgb.LGBMRegressor, lgb.LGBMRegressor]] = {}
        self._q_hat: dict[float, float] = {}
        self._calibration_scores: dict[float, np.ndarray] = {}
        self._is_fitted: bool = False
        self._is_calibrated: bool = False

    def _build_lgb_regressor(self, quantile_alpha: float) -> lgb.LGBMRegressor:
        cfg = self.config
        return lgb.LGBMRegressor(
            objective="quantile",
            alpha=quantile_alpha,
            n_estimators=cfg.n_estimators,
            learning_rate=cfg.learning_rate,
            max_depth=cfg.max_depth,
            num_leaves=cfg.num_leaves,
            subsample=cfg.subsample,
            subsample_freq=1,
            colsample_bytree=cfg.colsample_bytree,
            min_child_samples=cfg.min_child_samples,
            random_state=cfg.random_seed,
            n_jobs=cfg.n_jobs,
            deterministic=True,
            force_col_wise=True,
            verbose=-1,
        )

    def _prepare_features(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input X must be a pandas DataFrame.")

        target_col = self.config.target_column
        feature_df = X.drop(columns=[target_col]) if target_col in X.columns else X

        if fit:
            self._categorical_features = [
                c for c in self.config.categorical_features if c in feature_df.columns
            ]
            self._numeric_features = [
                c for c in feature_df.columns if c not in self._categorical_features
            ]
            transformers: list[tuple[str, object, list[str]]] = [
                ("num", "passthrough", self._numeric_features),
            ]
            if self._categorical_features:
                transformers.append(
                    (
                        "cat",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        self._categorical_features,
                    )
                )
            self._preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
            return np.asarray(self._preprocessor.fit_transform(feature_df), dtype=np.float64)

        if self._preprocessor is None:
            raise ValueError("Preprocessor is not fitted. Call fit() first.")

        expected_cols = self._numeric_features + self._categorical_features
        missing_cols = [c for c in expected_cols if c not in feature_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required feature columns: {missing_cols}")

        return np.asarray(
            self._preprocessor.transform(feature_df[expected_cols]), dtype=np.float64
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series | np.ndarray) -> CQRValuationEngine:
        """Fit preprocessor, median model, and lower/upper quantile models on train."""
        X_mat = self._prepare_features(X_train, fit=True)
        y_arr = np.asarray(y_train, dtype=np.float64)
        if X_mat.shape[0] != y_arr.shape[0]:
            raise ValueError("X_train and y_train must have the same number of rows.")

        self._median_model = self._build_lgb_regressor(quantile_alpha=0.50)
        self._median_model.fit(X_mat, y_arr)

        self._quantile_models = {}
        for cl in self.confidence_levels:
            half_alpha = (1.0 - cl) / 2.0
            lower_m = self._build_lgb_regressor(quantile_alpha=half_alpha)
            upper_m = self._build_lgb_regressor(quantile_alpha=1.0 - half_alpha)
            lower_m.fit(X_mat, y_arr)
            upper_m.fit(X_mat, y_arr)
            self._quantile_models[cl] = (lower_m, upper_m)

        self._q_hat = {}
        self._calibration_scores = {}
        self._is_fitted = True
        self._is_calibrated = False
        return self

    def _enforce_monotonicity(
        self,
        point_est: np.ndarray,
        lower_bounds: dict[float, np.ndarray],
        upper_bounds: dict[float, np.ndarray],
    ) -> tuple[np.ndarray, dict[float, np.ndarray], dict[float, np.ndarray]]:
        """Row-wise quantile rearrangement guaranteeing zero crossings across nested levels."""
        levels_desc = sorted(self.confidence_levels, reverse=True)
        levels_asc = sorted(self.confidence_levels)

        cols = [lower_bounds[cl] for cl in levels_desc]
        cols.append(point_est)
        cols.extend(upper_bounds[cl] for cl in levels_asc)

        rearranged = np.sort(np.column_stack(cols), axis=1)
        n_levels = len(self.confidence_levels)
        new_lower = {cl: rearranged[:, i] for i, cl in enumerate(levels_desc)}
        new_point = rearranged[:, n_levels]
        new_upper = {cl: rearranged[:, n_levels + 1 + i] for i, cl in enumerate(levels_asc)}
        return new_point, new_lower, new_upper

    def _predict_raw_quantiles(
        self, X_mat: np.ndarray
    ) -> tuple[np.ndarray, dict[float, np.ndarray], dict[float, np.ndarray]]:
        if not self._is_fitted or self._median_model is None:
            raise ValueError("Model must be fitted before prediction or calibration.")

        point_est = np.asarray(self._median_model.predict(X_mat), dtype=np.float64)
        lower_raw: dict[float, np.ndarray] = {}
        upper_raw: dict[float, np.ndarray] = {}
        for cl, (lower_m, upper_m) in self._quantile_models.items():
            lower_raw[cl] = np.asarray(lower_m.predict(X_mat), dtype=np.float64)
            upper_raw[cl] = np.asarray(upper_m.predict(X_mat), dtype=np.float64)

        return self._enforce_monotonicity(point_est, lower_raw, upper_raw)

    def calibrate(
        self, X_cal: pd.DataFrame, y_cal: pd.Series | np.ndarray
    ) -> CQRValuationEngine:
        """Compute finite-sample conformal quantiles Q_hat on the calibration split."""
        if not self._is_fitted:
            raise ValueError("CQRValuationEngine.calibrate() called before fit().")

        X_mat = self._prepare_features(X_cal, fit=False)
        y_arr = np.asarray(y_cal, dtype=np.float64)
        n_cal = y_arr.shape[0]
        if X_mat.shape[0] != n_cal:
            raise ValueError("X_cal and y_cal must have the same number of rows.")
        if n_cal == 0:
            raise ValueError("Calibration set must be non-empty.")

        _, lower_raw, upper_raw = self._predict_raw_quantiles(X_mat)

        self._q_hat = {}
        self._calibration_scores = {}
        for cl in self.confidence_levels:
            scores = np.maximum(lower_raw[cl] - y_arr, y_arr - upper_raw[cl])
            # Exact finite-sample order statistic ceil((n + 1) * cl) / n for exchangeability
            q_level = min(1.0, float(np.ceil((n_cal + 1) * cl)) / n_cal)
            self._q_hat[cl] = float(np.quantile(scores, q_level, method="higher"))
            self._calibration_scores[cl] = scores

        self._is_calibrated = True
        return self

    def predict_raw(
        self, X: pd.DataFrame
    ) -> tuple[np.ndarray, dict[float, np.ndarray], dict[float, np.ndarray]]:
        """Return uncalibrated monotonic median and quantile bounds."""
        if not self._is_fitted:
            raise ValueError("CQRValuationEngine.predict_raw() called before fit().")
        return self._predict_raw_quantiles(self._prepare_features(X, fit=False))

    def get_calibration_scores(self, confidence_level: float = 0.90) -> np.ndarray:
        """Return calibration non-conformity scores for the requested confidence level."""
        if not self._is_calibrated:
            raise ValueError("Engine must be calibrated before accessing calibration scores.")
        if confidence_level not in self._calibration_scores:
            raise ValueError(f"Confidence level {confidence_level} not in {self.confidence_levels}.")
        return self._calibration_scores[confidence_level].copy()

    def _assign_risk_tiers(self, interval_width_90: np.ndarray) -> pd.Categorical:
        t_low, t_med, t_high = self.config.risk_tier_thresholds
        tiers = np.where(
            interval_width_90 < t_low,
            "LOW",
            np.where(
                interval_width_90 < t_med,
                "MEDIUM",
                np.where(interval_width_90 < t_high, "HIGH", "EXTREME"),
            ),
        )
        return pd.Categorical(
            tiers, categories=["LOW", "MEDIUM", "HIGH", "EXTREME"], ordered=True
        )

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Generate conformalized point estimates, nested intervals, and risk tiers."""
        if not self._is_fitted:
            raise ValueError("CQRValuationEngine.predict() called before fit().")
        if not self._is_calibrated:
            raise ValueError("CQRValuationEngine.predict() called before calibrate().")

        point_raw, lower_raw, upper_raw = self._predict_raw_quantiles(
            self._prepare_features(X, fit=False)
        )
        lower_cal = {cl: lower_raw[cl] - self._q_hat[cl] for cl in self.confidence_levels}
        upper_cal = {cl: upper_raw[cl] + self._q_hat[cl] for cl in self.confidence_levels}

        # Re-apply monotonicity because a negative Q_hat can invert nested intervals
        point_est, lower_cal, upper_cal = self._enforce_monotonicity(
            point_raw, lower_cal, upper_cal
        )

        output: dict[str, object] = {"point_estimate": point_est}
        for cl in self.confidence_levels:
            pct = int(round(cl * 100))
            output[f"lower_{pct}"] = lower_cal[cl]
            output[f"upper_{pct}"] = upper_cal[cl]

        ref_cl = 0.90 if 0.90 in self.confidence_levels else self.confidence_levels[0]
        interval_width_90 = upper_cal[ref_cl] - lower_cal[ref_cl]
        uncertainty_bps = (
            (interval_width_90 / 2.0) / np.maximum(np.abs(point_est), 1e-6)
        ) * 10_000.0

        output["interval_width_90"] = interval_width_90
        output["uncertainty_bps"] = uncertainty_bps
        output["liquidity_risk_tier"] = self._assign_risk_tiers(interval_width_90)
        return pd.DataFrame(output, index=X.index)

    def metrics(
        self, y_true: pd.Series | np.ndarray, preds_df: pd.DataFrame
    ) -> dict[str, float]:
        """Compute point accuracy, empirical coverage, interval width, and 90% Winkler score."""
        y_arr = np.asarray(y_true, dtype=np.float64)
        point_est = preds_df["point_estimate"].to_numpy(dtype=np.float64)
        errors = y_arr - point_est

        results: dict[str, float] = {
            "MAE": float(np.mean(np.abs(errors))),
            "RMSE": float(np.sqrt(np.mean(errors**2))),
            "MAPE": float(
                np.mean(np.abs(errors) / np.maximum(np.abs(y_arr), 1e-6)) * 100.0
            ),
        }

        for cl in self.confidence_levels:
            pct = int(round(cl * 100))
            low = preds_df[f"lower_{pct}"].to_numpy(dtype=np.float64)
            high = preds_df[f"upper_{pct}"].to_numpy(dtype=np.float64)
            results[f"empirical_coverage_{pct}"] = float(np.mean((y_arr >= low) & (y_arr <= high)))

        low_90 = preds_df["lower_90"].to_numpy(dtype=np.float64)
        high_90 = preds_df["upper_90"].to_numpy(dtype=np.float64)
        width_90 = high_90 - low_90
        winkler_90 = (
            width_90
            + (2.0 / 0.10) * np.maximum(low_90 - y_arr, 0.0)
            + (2.0 / 0.10) * np.maximum(y_arr - high_90, 0.0)
        )
        results["mean_interval_width_90"] = float(np.mean(width_90))
        results["winkler_score_90"] = float(np.mean(winkler_90))
        return results
