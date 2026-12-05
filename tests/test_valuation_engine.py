"""Unit and integration tests for the CQRValuationEngine."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import ModelConfig, SimulationConfig
from src.data_generator import IlliquidBondMarketSimulator
from src.valuation_engine import CQRValuationEngine


@pytest.fixture(scope="module")
def simulated_splits():
    """Generate a single deterministic 6000-sample market dataset for Phase 2 tests."""
    sim = IlliquidBondMarketSimulator(SimulationConfig(random_seed=42))
    return sim.generate_splits(n_samples=6000)


@pytest.fixture(scope="module")
def fitted_engine(simulated_splits):
    """Fit and calibrate CQRValuationEngine strictly on train and calibration splits."""
    train_df = simulated_splits["train"]
    cal_df = simulated_splits["calibration"]

    target = "clean_price"
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_cal = cal_df.drop(columns=[target])
    y_cal = cal_df[target]

    engine = CQRValuationEngine(ModelConfig(random_seed=42))
    engine.fit(X_train, y_train)
    engine.calibrate(X_cal, y_cal)
    return engine


def test_lifecycle_guards(simulated_splits) -> None:
    """Calling calibrate() or predict() out of order must raise ValueError."""
    cal_df = simulated_splits["calibration"]
    X_cal = cal_df.drop(columns=["clean_price"])
    y_cal = cal_df["clean_price"]

    engine = CQRValuationEngine()
    with pytest.raises(ValueError, match="before fit"):
        engine.calibrate(X_cal, y_cal)
    with pytest.raises(ValueError, match="before fit"):
        engine.predict(X_cal)

    train_df = simulated_splits["train"]
    engine.fit(train_df.drop(columns=["clean_price"]), train_df["clean_price"])
    with pytest.raises(ValueError, match="before calibrate"):
        engine.predict(X_cal)


def test_prediction_schema_and_metrics(simulated_splits, fitted_engine) -> None:
    """Verify prediction DataFrame columns, risk tiers, and evaluation metrics."""
    test_normal = simulated_splits["test_normal"]
    X_test = test_normal.drop(columns=["clean_price"])
    y_test = test_normal["clean_price"]

    preds = fitted_engine.predict(X_test)
    expected_cols = [
        "point_estimate",
        "lower_80",
        "upper_80",
        "lower_90",
        "upper_90",
        "lower_95",
        "upper_95",
        "interval_width_90",
        "uncertainty_bps",
        "liquidity_risk_tier",
    ]
    assert list(preds.columns) == expected_cols
    assert preds.index.equals(test_normal.index)
    assert not preds.isna().any().any()
    assert set(preds["liquidity_risk_tier"].dropna().unique()).issubset(
        {"LOW", "MEDIUM", "HIGH", "EXTREME"}
    )

    eval_metrics = fitted_engine.metrics(y_test, preds)
    assert eval_metrics["MAE"] > 0.0
    assert eval_metrics["RMSE"] >= eval_metrics["MAE"]
    assert eval_metrics["MAPE"] > 0.0
    assert eval_metrics["mean_interval_width_90"] > 0.0
    assert eval_metrics["winkler_score_90"] >= eval_metrics["mean_interval_width_90"]


def test_zero_quantile_crossing(simulated_splits, fitted_engine) -> None:
    """Nested conformalized intervals and median must never cross."""
    for split_name in ("test_normal", "test_shock"):
        df = simulated_splits[split_name]
        preds = fitted_engine.predict(df.drop(columns=["clean_price"]))

        assert (preds["lower_95"] <= preds["lower_90"]).all(), split_name
        assert (preds["lower_90"] <= preds["lower_80"]).all(), split_name
        assert (preds["lower_80"] <= preds["point_estimate"]).all(), split_name
        assert (preds["point_estimate"] <= preds["upper_80"]).all(), split_name
        assert (preds["upper_80"] <= preds["upper_90"]).all(), split_name
        assert (preds["upper_90"] <= preds["upper_95"]).all(), split_name


def test_finite_sample_coverage(simulated_splits, fitted_engine) -> None:
    """Empirical 90% and 95% coverage on test_normal must meet finite-sample targets."""
    test_normal = simulated_splits["test_normal"]
    preds = fitted_engine.predict(test_normal.drop(columns=["clean_price"]))
    eval_metrics = fitted_engine.metrics(test_normal["clean_price"], preds)

    cov_90 = eval_metrics["empirical_coverage_90"]
    cov_95 = eval_metrics["empirical_coverage_95"]

    assert 0.87 <= cov_90 <= 0.94, f"90% coverage out of bounds: {cov_90:.4f}"
    assert 0.92 <= cov_95 <= 0.98, f"95% coverage out of bounds: {cov_95:.4f}"


def test_heteroscedastic_adaptation(simulated_splits, fitted_engine) -> None:
    """Mean interval_width_90 must be strictly wider for illiquid bonds than liquid bonds."""
    test_normal = simulated_splits["test_normal"]
    preds = fitted_engine.predict(test_normal.drop(columns=["clean_price"]))

    illiquid_mask = test_normal["days_since_last_trade"] > 60.0
    liquid_mask = test_normal["days_since_last_trade"] < 5.0

    assert illiquid_mask.sum() >= 20
    assert liquid_mask.sum() >= 20

    mean_width_illiquid = float(np.mean(preds.loc[illiquid_mask, "interval_width_90"]))
    mean_width_liquid = float(np.mean(preds.loc[liquid_mask, "interval_width_90"]))

    assert mean_width_illiquid > mean_width_liquid, (
        f"Expected illiquid width ({mean_width_illiquid:.4f}) > "
        f"liquid width ({mean_width_liquid:.4f})"
    )
