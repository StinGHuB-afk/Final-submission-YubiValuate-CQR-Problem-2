"""Immutable simulation and model configurations."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

GLOBAL_RANDOM_SEED: int = 42

SECTOR_CATEGORIES: tuple[str, ...] = (
    "PSU",
    "NBFC",
    "Infra",
    "Manufacturing",
    "RealEstate",
)

CREDIT_RATING_LABELS: Mapping[int, str] = MappingProxyType(
    {1: "AAA", 2: "AA+", 3: "AA", 4: "A+", 5: "A", 6: "BBB+", 7: "BBB", 8: "BB"}
)

DEFAULT_CREDIT_SPREAD_BPS: Mapping[int, float] = MappingProxyType(
    {1: 45.0, 2: 70.0, 3: 95.0, 4: 135.0, 5: 185.0, 6: 255.0, 7: 340.0, 8: 475.0}
)

DEFAULT_SECTOR_SPREAD_BPS: Mapping[str, float] = MappingProxyType(
    {"PSU": 0.0, "Manufacturing": 20.0, "Infra": 35.0, "NBFC": 50.0, "RealEstate": 85.0}
)

DEFAULT_RATING_PROBS: tuple[float, ...] = (0.18, 0.16, 0.18, 0.15, 0.13, 0.09, 0.07, 0.04)
DEFAULT_SECTOR_PROBS: tuple[float, ...] = (0.25, 0.25, 0.20, 0.20, 0.10)


@dataclass(frozen=True)
class SimulationConfig:
    """Immutable parameters for the illiquid corporate bond market simulator."""

    random_seed: int = GLOBAL_RANDOM_SEED
    par_value: float = 100.0

    # Nelson-Siegel yield curve parameters (yield in %)
    ns_beta0: float = 7.35
    ns_beta1: float = -0.95
    ns_beta2: float = 0.45
    ns_tau: float = 2.20

    min_maturity_years: float = 0.5
    max_maturity_years: float = 15.0
    min_coupon_rate: float = 5.5
    max_coupon_rate: float = 12.5
    min_days_since_trade: float = 0.0
    max_days_since_trade: float = 180.0
    min_issue_size_cr: float = 50.0
    max_issue_size_cr: float = 5000.0

    illiquidity_lognormal_mu_normal: float = 2.2
    illiquidity_lognormal_sigma_normal: float = 1.15
    illiquidity_lognormal_mu_shock: float = 3.1
    illiquidity_lognormal_sigma_shock: float = 1.05

    sectors: tuple[str, ...] = SECTOR_CATEGORIES
    sector_probs: tuple[float, ...] = DEFAULT_SECTOR_PROBS
    rating_probs: tuple[float, ...] = DEFAULT_RATING_PROBS
    credit_spread_bps: Mapping[int, float] = DEFAULT_CREDIT_SPREAD_BPS
    sector_spread_bps: Mapping[str, float] = DEFAULT_SECTOR_SPREAD_BPS

    illiquidity_premium_base_bps: float = 4.5
    base_noise_std: float = 0.12
    illiquidity_noise_scale: float = 0.085
    rating_noise_scale: float = 0.14
    shock_noise_multiplier: float = 2.15
    min_clean_price: float = 1.0

    train_frac: float = 0.50
    calibration_frac: float = 0.20
    test_normal_frac: float = 0.15
    test_shock_frac: float = 0.15


@dataclass(frozen=True)
class ModelConfig:
    """Immutable parameters for LightGBM quantile models and CQR calibration."""

    random_seed: int = GLOBAL_RANDOM_SEED
    target_column: str = "clean_price"
    categorical_features: tuple[str, ...] = ("sector_risk_factor",)
    quantiles: tuple[float, ...] = (0.05, 0.50, 0.95)
    confidence_levels: tuple[float, ...] = (0.80, 0.90, 0.95)
    alpha: float = 0.10
    risk_tier_thresholds: tuple[float, float, float] = (1.5, 3.5, 7.0)

    n_estimators: int = 300
    learning_rate: float = 0.05
    max_depth: int = 6
    num_leaves: int = 31
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    min_child_samples: int = 20
    n_jobs: int = 1
