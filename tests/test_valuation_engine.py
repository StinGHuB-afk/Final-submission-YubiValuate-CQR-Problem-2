"""Tests for CQRValuationEngine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ModelConfig, SimulationConfig
from src.data_generator import IlliquidBondMarketSimulator
from src.valuation_engine import CQRValuationEngine


@pytest.fixture(scope="module")
def simulated_splits() -> dict[str, pd.DataFrame]:
    return IlliquidBondMarketSimulator(SimulationConfig(random_seed=42)).generate_splits(
        n_samples=6000
    )


@pytest.fixture(scope="module")
def fitted_engine(simulated_splits: dict[str, pd.DataFrame]) -> CQRValuationEngine:
    train_df = simulated_splits["train"]
    cal_df = simulated_splits["calibration"]

    engine = CQRValuationEngine(ModelConfig(random_seed=42))
    engine.fit(train_df.drop(columns=["clean_price"]), train_df["clean_price"])
    engine.calibrate(cal_df.drop(columns=["clean_price"]), cal_df["clean_price"])
    return engine


def test_lifecycle_guards(simulated_splits: dict[str, pd.DataFrame]) -> None:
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


def test_prediction_schema_and_metrics(
    simulated_splits: dict[str, pd.DataFrame], fitted_engine: CQRValuationEngine
) -> None:
    test_normal = simulated_splits["test_normal"]
    preds = fitted_engine.predict(test_normal.drop(columns=["clean_price"]))

    assert list(preds.columns) == [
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
    assert preds.index.equals(test_normal.index)
    assert not preds.isna().any().any()
    assert set(preds["liquidity_risk_tier"].dropna().unique()).issubset(
        {"LOW", "MEDIUM", "HIGH", "EXTREME"}
    )

    m = fitted_engine.metrics(test_normal["clean_price"], preds)
    assert m["MAE"] > 0.0
    assert m["RMSE"] >= m["MAE"]
    assert m["MAPE"] > 0.0
    assert m["mean_interval_width_90"] > 0.0
    assert m["winkler_score_90"] >= m["mean_interval_width_90"]


def test_zero_quantile_crossing(
    simulated_splits: dict[str, pd.DataFrame], fitted_engine: CQRValuationEngine
) -> None:
    for split_name in ("test_normal", "test_shock"):
        df = simulated_splits[split_name]
        preds = fitted_engine.predict(df.drop(columns=["clean_price"]))

        assert (preds["lower_95"] <= preds["lower_90"]).all(), split_name
        assert (preds["lower_90"] <= preds["lower_80"]).all(), split_name
        assert (preds["lower_80"] <= preds["point_estimate"]).all(), split_name
        assert (preds["point_estimate"] <= preds["upper_80"]).all(), split_name
        assert (preds["upper_80"] <= preds["upper_90"]).all(), split_name
        assert (preds["upper_90"] <= preds["upper_95"]).all(), split_name


def test_finite_sample_coverage(
    simulated_splits: dict[str, pd.DataFrame], fitted_engine: CQRValuationEngine
) -> None:
    test_normal = simulated_splits["test_normal"]
    preds = fitted_engine.predict(test_normal.drop(columns=["clean_price"]))
    m = fitted_engine.metrics(test_normal["clean_price"], preds)

    cov_90 = m["empirical_coverage_90"]
    cov_95 = m["empirical_coverage_95"]
    assert 0.87 <= cov_90 <= 0.94, f"90% coverage out of bounds: {cov_90:.4f}"
    assert 0.92 <= cov_95 <= 0.98, f"95% coverage out of bounds: {cov_95:.4f}"


def test_heteroscedastic_adaptation(
    simulated_splits: dict[str, pd.DataFrame], fitted_engine: CQRValuationEngine
) -> None:
    test_normal = simulated_splits["test_normal"]
    preds = fitted_engine.predict(test_normal.drop(columns=["clean_price"]))

    illiquid_mask = test_normal["days_since_last_trade"] > 60.0
    liquid_mask = test_normal["days_since_last_trade"] < 5.0
    assert illiquid_mask.sum() >= 20
    assert liquid_mask.sum() >= 20

    width_illiquid = float(np.mean(preds.loc[illiquid_mask, "interval_width_90"]))
    width_liquid = float(np.mean(preds.loc[liquid_mask, "interval_width_90"]))
    assert width_illiquid > width_liquid, (
        f"Expected illiquid width ({width_illiquid:.4f}) > liquid width ({width_liquid:.4f})"
    )
