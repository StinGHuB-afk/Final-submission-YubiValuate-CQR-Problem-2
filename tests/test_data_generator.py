"""Tests for the fixed-income illiquid bond market simulator."""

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


@pytest.fixture(scope="module")
def splits_6000() -> dict[str, pd.DataFrame]:
    return IlliquidBondMarketSimulator(SimulationConfig(random_seed=42)).generate_splits(
        n_samples=6000
    )


def test_configs_are_immutable_and_seeded() -> None:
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
    splits_a = IlliquidBondMarketSimulator(SimulationConfig(random_seed=42)).generate_splits(1000)
    splits_b = IlliquidBondMarketSimulator(SimulationConfig(random_seed=42)).generate_splits(1000)

    assert list(splits_a.keys()) == ["train", "calibration", "test_normal", "test_shock"]
    for name in splits_a:
        pd.testing.assert_frame_equal(splits_a[name], splits_b[name])


def test_no_nans_positive_prices_and_feature_bounds(
    splits_6000: dict[str, pd.DataFrame],
) -> None:
    total_rows = 0
    for name, df in splits_6000.items():
        total_rows += len(df)
        assert list(df.columns) == EXPECTED_COLUMNS
        assert not df.isna().any().any(), f"NaNs detected in {name}"
        assert (df["clean_price"] > 0.0).all(), f"Non-positive clean_price in {name}"
        assert df["time_to_maturity"].between(0.5, 15.0).all()
        assert df["coupon_rate"].between(5.5, 12.5).all()
        assert df["credit_rating_score"].isin(range(1, 9)).all()
        assert df["days_since_last_trade"].between(0.0, 180.0).all()
        assert df["issue_size_cr"].between(50.0, 5000.0).all()
        assert set(df["sector_risk_factor"].cat.categories) == set(SECTOR_CATEGORIES)

        expected_regime = 1 if name == "test_shock" else 0
        assert (df["market_volatility_regime"] == expected_regime).all()

    assert total_rows == 6000


def test_strictly_disjoint_splits(splits_6000: dict[str, pd.DataFrame]) -> None:
    seen_ids: set[str] = set()
    for name, df in splits_6000.items():
        ids = set(df.index)
        assert len(ids) == len(df), f"Duplicate bond_ids in {name}"
        overlap = seen_ids.intersection(ids)
        assert not overlap, f"Split leakage in {name}: {len(overlap)} overlapping IDs"
        seen_ids.update(ids)

    assert len(seen_ids) == 6000


def test_heteroscedasticity_invariant(splits_6000: dict[str, pd.DataFrame]) -> None:
    combined = pd.concat(
        [splits_6000["train"], splits_6000["calibration"], splits_6000["test_normal"]],
        axis=0,
    )
    illiquid_low_rated = combined[
        (combined["days_since_last_trade"] > 60.0) & (combined["credit_rating_score"] >= 5)
    ]
    liquid_aaa = combined[
        (combined["days_since_last_trade"] < 5.0) & (combined["credit_rating_score"] == 1)
    ]

    assert len(illiquid_low_rated) >= 30
    assert len(liquid_aaa) >= 30

    var_illiquid = float(np.var(illiquid_low_rated["clean_price"], ddof=1))
    var_liquid_aaa = float(np.var(liquid_aaa["clean_price"], ddof=1))
    assert var_illiquid > var_liquid_aaa, (
        f"Expected illiquid/low-rated var ({var_illiquid:.4f}) > liquid/AAA ({var_liquid_aaa:.4f})"
    )
