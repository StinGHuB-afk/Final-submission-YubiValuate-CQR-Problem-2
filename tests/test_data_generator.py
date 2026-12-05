"""Unit tests for the fixed-income illiquid bond market simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import GLOBAL_RANDOM_SEED, SECTOR_CATEGORIES, ModelConfig, SimulationConfig
from src.data_generator import IlliquidBondMarketSimulator


EXPECTED_COLUMNS = [
    "time_to_maturity",
    "coupon_rate",
    "credit_rating_score",
    "gsec_benchmark_yield",
    "days_since_last_trade",
    "bid_ask_spread_bps",
    "issue_size_cr",
    "sector_risk_factor",
    "market_volatility_regime",
    "clean_price",
]


def test_configs_are_immutable_and_seeded() -> None:
    """SimulationConfig and ModelConfig must be frozen and default to seed 42."""
    sim_cfg = SimulationConfig()
    model_cfg = ModelConfig()

    assert GLOBAL_RANDOM_SEED == 42
    assert sim_cfg.random_seed == 42
    assert model_cfg.random_seed == 42

    with pytest.raises(Exception):
        sim_cfg.random_seed = 99  # type: ignore[misc]

    with pytest.raises(Exception):
        model_cfg.alpha = 0.05  # type: ignore[misc]


def test_deterministic_reproducibility() -> None:
    """Same seed must produce bit-for-bit identical DataFrames across all splits."""
    sim_a = IlliquidBondMarketSimulator(SimulationConfig(random_seed=42))
    sim_b = IlliquidBondMarketSimulator(SimulationConfig(random_seed=42))

    splits_a = sim_a.generate_splits(n_samples=1000)
    splits_b = sim_b.generate_splits(n_samples=1000)

    assert list(splits_a.keys()) == ["train", "calibration", "test_normal", "test_shock"]
    for split_name in splits_a:
        pd.testing.assert_frame_equal(splits_a[split_name], splits_b[split_name])


def test_no_nans_positive_prices_and_feature_bounds() -> None:
    """Generated splits must have no NaNs, strictly positive prices, and valid bounds."""
    sim = IlliquidBondMarketSimulator()
    splits = sim.generate_splits(n_samples=2000)

    total_rows = 0
    for split_name, df in splits.items():
        total_rows += len(df)
        assert list(df.columns) == EXPECTED_COLUMNS
        assert not df.isna().any().any(), f"Found NaNs in {split_name}"
        assert (df["clean_price"] > 0.0).all(), f"Non-positive price in {split_name}"
        assert df["time_to_maturity"].between(0.5, 15.0).all()
        assert df["coupon_rate"].between(5.5, 12.5).all()
        assert df["credit_rating_score"].isin(range(1, 9)).all()
        assert df["days_since_last_trade"].between(0.0, 180.0).all()
        assert df["issue_size_cr"].between(50.0, 5000.0).all()
        assert set(df["sector_risk_factor"].cat.categories) == set(SECTOR_CATEGORIES)

        if split_name == "test_shock":
            assert (df["market_volatility_regime"] == 1).all()
        else:
            assert (df["market_volatility_regime"] == 0).all()

    assert total_rows == 2000


def test_strictly_disjoint_splits() -> None:
    """All four splits must be strictly disjoint with zero overlapping bond IDs or rows."""
    sim = IlliquidBondMarketSimulator()
    splits = sim.generate_splits(n_samples=6000)

    seen_ids: set[str] = set()
    for split_name, df in splits.items():
        ids = set(df.index)
        assert len(ids) == len(df), f"Duplicate bond_ids within {split_name}"
        overlap = seen_ids.intersection(ids)
        assert not overlap, f"Leakage detected in {split_name}: {len(overlap)} overlapping IDs"
        seen_ids.update(ids)

    assert len(seen_ids) == 6000


def test_heteroscedasticity_invariant() -> None:
    """Empirical price variance of illiquid/low-rated bonds must exceed liquid/AAA bonds."""
    sim = IlliquidBondMarketSimulator()
    splits = sim.generate_splits(n_samples=6000)
    combined = pd.concat(
        [splits["train"], splits["calibration"], splits["test_normal"]],
        axis=0,
    )

    # Compare residuals around the true DCF fair value or empirical price variance
    # directly as specified: illiquid/low-rated (days > 60) vs liquid/AAA (days < 5).
    illiquid_low_rated = combined[
        (combined["days_since_last_trade"] > 60.0)
        & (combined["credit_rating_score"] >= 5)
    ]
    liquid_aaa = combined[
        (combined["days_since_last_trade"] < 5.0)
        & (combined["credit_rating_score"] == 1)
    ]

    assert len(illiquid_low_rated) >= 30, "Insufficient illiquid/low-rated samples for test"
    assert len(liquid_aaa) >= 30, "Insufficient liquid/AAA samples for test"

    var_illiquid = float(np.var(illiquid_low_rated["clean_price"], ddof=1))
    var_liquid_aaa = float(np.var(liquid_aaa["clean_price"], ddof=1))

    assert var_illiquid > var_liquid_aaa, (
        f"Expected illiquid/low-rated variance ({var_illiquid:.4f}) > "
        f"liquid/AAA variance ({var_liquid_aaa:.4f})"
    )
