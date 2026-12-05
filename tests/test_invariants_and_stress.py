"""Invariant verification and adversarial stress-test suite."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from src.adaptive_calibrator import AdaptiveConformalWrapper
from src.config import SECTOR_CATEGORIES, ModelConfig, SimulationConfig
from src.data_generator import IlliquidBondMarketSimulator
from src.valuation_engine import CQRValuationEngine


@pytest.fixture(scope="module")
def market_splits() -> dict[str, pd.DataFrame]:
    return IlliquidBondMarketSimulator(SimulationConfig(random_seed=42)).generate_splits(
        n_samples=6000
    )


@pytest.fixture(scope="module")
def calibrated_engine(market_splits: dict[str, pd.DataFrame]) -> CQRValuationEngine:
    train_df = market_splits["train"]
    cal_df = market_splits["calibration"]

    engine = CQRValuationEngine(ModelConfig(random_seed=42))
    engine.fit(train_df.drop(columns=["clean_price"]), train_df["clean_price"])
    engine.calibrate(cal_df.drop(columns=["clean_price"]), cal_df["clean_price"])
    return engine


def test_invariant_1_guardrail_against_uncalibrated_inference(
    market_splits: dict[str, pd.DataFrame],
) -> None:
    train_df = market_splits["train"]
    X_test = market_splits["test_normal"].drop(columns=["clean_price"])

    unfitted = CQRValuationEngine(ModelConfig(random_seed=42))
    with pytest.raises((ValueError, RuntimeError)):
        unfitted.predict(X_test)

    fitted_only = CQRValuationEngine(ModelConfig(random_seed=42))
    fitted_only.fit(train_df.drop(columns=["clean_price"]), train_df["clean_price"])
    with pytest.raises((ValueError, RuntimeError)):
        fitted_only.predict(X_test)


def test_invariant_2_adversarial_ood_stability_and_zero_crossing(
    calibrated_engine: CQRValuationEngine,
) -> None:
    rng = np.random.default_rng(42)
    n_adv = 500

    adv_df = pd.DataFrame(
        {
            "time_to_maturity": rng.choice([0.05, 0.25, 15.0, 30.0], size=n_adv),
            "coupon_rate": rng.choice([0.0, 2.5, 18.0, 25.0], size=n_adv),
            "credit_rating_score": rng.choice([1, 4, 8], size=n_adv),
            "gsec_benchmark_yield": rng.uniform(3.0, 14.0, size=n_adv),
            "days_since_last_trade": rng.choice([0.0, 180.0, 365.0], size=n_adv),
            "bid_ask_spread_bps": rng.choice([1.0, 250.0, 500.0], size=n_adv),
            "issue_size_cr": rng.choice([1.0, 10.0, 10000.0], size=n_adv),
            "sector_risk_factor": pd.Categorical(
                rng.choice(list(SECTOR_CATEGORIES), size=n_adv),
                categories=list(SECTOR_CATEGORIES),
            ),
            "market_volatility_regime": rng.choice([0, 1], size=n_adv),
        }
    )

    preds = calibrated_engine.predict(adv_df)
    numeric_cols = [
        "point_estimate",
        "lower_80",
        "upper_80",
        "lower_90",
        "upper_90",
        "lower_95",
        "upper_95",
        "interval_width_90",
        "uncertainty_bps",
    ]
    numeric_vals = preds[numeric_cols].to_numpy(dtype=np.float64)
    assert not np.isnan(numeric_vals).any(), "NaN in adversarial OOD predictions"
    assert not np.isinf(numeric_vals).any(), "Inf in adversarial OOD predictions"

    assert (preds["lower_95"] <= preds["lower_90"]).all()
    assert (preds["lower_90"] <= preds["lower_80"]).all()
    assert (preds["lower_80"] <= preds["point_estimate"]).all()
    assert (preds["point_estimate"] <= preds["upper_80"]).all()
    assert (preds["upper_80"] <= preds["upper_90"]).all()
    assert (preds["upper_90"] <= preds["upper_95"]).all()


def test_invariant_3_rating_tier_uncertainty_ordering(
    market_splits: dict[str, pd.DataFrame], calibrated_engine: CQRValuationEngine
) -> None:
    test_df = market_splits["test_normal"]
    preds = calibrated_engine.predict(test_df.drop(columns=["clean_price"]))

    low_rated_mask = test_df["credit_rating_score"] >= 6
    high_rated_mask = test_df["credit_rating_score"] <= 2
    assert low_rated_mask.sum() >= 30
    assert high_rated_mask.sum() >= 30

    width_low = float(np.mean(preds.loc[low_rated_mask, "interval_width_90"]))
    width_high = float(np.mean(preds.loc[high_rated_mask, "interval_width_90"]))
    assert width_low > width_high, (
        f"Expected lower-rated width ({width_low:.4f}) > AAA/AA+ width ({width_high:.4f})"
    )


def test_invariant_4_liquidity_shock_recovery_aci_vs_static(
    market_splits: dict[str, pd.DataFrame], calibrated_engine: CQRValuationEngine
) -> None:
    shock_df = market_splits["test_shock"]
    X_shock = shock_df.drop(columns=["clean_price"])
    y_shock = shock_df["clean_price"]

    static_cov = calibrated_engine.metrics(y_shock, calibrated_engine.predict(X_shock))[
        "empirical_coverage_90"
    ]
    aci_preds = AdaptiveConformalWrapper(calibrated_engine).predict_stream_adaptive(
        X_shock, y_shock, target_alpha=0.10, gamma=0.05
    )

    assert list(aci_preds.columns) == [
        "point_estimate",
        "lower_adaptive",
        "upper_adaptive",
        "alpha_t",
        "covered",
        "rolling_coverage_50",
    ]
    assert (aci_preds["lower_adaptive"] <= aci_preds["point_estimate"]).all()
    assert (aci_preds["point_estimate"] <= aci_preds["upper_adaptive"]).all()

    aci_cov = float(aci_preds["covered"].mean())
    assert 0.85 <= aci_cov <= 0.95, (
        f"ACI shock coverage {aci_cov:.4f} outside [0.85, 0.95] (static={static_cov:.4f})"
    )


def test_invariant_5_latency_sla_benchmark(
    market_splits: dict[str, pd.DataFrame], calibrated_engine: CQRValuationEngine
) -> None:
    base_df = market_splits["test_normal"].drop(columns=["clean_price"])
    X_1000 = pd.concat([base_df, base_df.iloc[: 1000 - len(base_df)]], axis=0)
    assert len(X_1000) == 1000

    start = time.perf_counter()
    preds = calibrated_engine.predict(X_1000)
    elapsed = time.perf_counter() - start

    assert len(preds) == 1000
    assert elapsed < 1.0, f"Batch inference on 1,000 bonds took {elapsed:.3f}s (SLA < 1.0s)"
