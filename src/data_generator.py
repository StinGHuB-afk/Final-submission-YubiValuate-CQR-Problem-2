"""Fixed-income illiquid corporate bond market simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SECTOR_CATEGORIES, SimulationConfig


class IlliquidBondMarketSimulator:
    """Simulates fixed-income corporate bond pricing with heteroscedastic illiquidity noise.

    Generates synthetic corporate bond observations grounded in a Nelson-Siegel
    risk-free G-Sec yield curve, credit/sector spreads, illiquidity premia,
    semi-annual discounted cash flow (DCF) clean pricing, and non-linear
    heteroscedastic market microstructure noise.
    """

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config: SimulationConfig = config if config is not None else SimulationConfig()
        self._validate_config()

    def _validate_config(self) -> None:
        total_frac = (
            self.config.train_frac
            + self.config.calibration_frac
            + self.config.test_normal_frac
            + self.config.test_shock_frac
        )
        if not np.isclose(total_frac, 1.0, atol=1e-6):
            raise ValueError(
                f"Split fractions must sum to 1.0, got {total_frac:.6f}."
            )

    def nelson_siegel_yield(self, maturity: np.ndarray) -> np.ndarray:
        """Compute risk-free G-Sec benchmark yield (%) via the Nelson-Siegel curve."""
        t = np.maximum(np.asarray(maturity, dtype=np.float64), 1e-4)
        tau = self.config.ns_tau
        x = t / tau
        factor1 = (1.0 - np.exp(-x)) / x
        factor2 = factor1 - np.exp(-x)
        return (
            self.config.ns_beta0
            + self.config.ns_beta1 * factor1
            + self.config.ns_beta2 * factor2
        )

    def _compute_dcf_clean_price(
        self,
        time_to_maturity: np.ndarray,
        coupon_rate: np.ndarray,
        annual_yield_pct: np.ndarray,
    ) -> np.ndarray:
        """Compute semi-annual DCF clean price around par = 100.0."""
        par = self.config.par_value
        n_samples = time_to_maturity.shape[0]
        r_semi = np.maximum(annual_yield_pct / 100.0, 1e-4) / 2.0
        c_semi = (coupon_rate / 100.0) * par / 2.0

        clean_prices = np.empty(n_samples, dtype=np.float64)
        for idx in range(n_samples):
            t_mat = float(time_to_maturity[idx])
            n_periods = int(np.ceil(2.0 * t_mat))
            # Time (in years) to each remaining semi-annual cash flow
            k = np.arange(1, n_periods + 1, dtype=np.float64)
            cf_times = t_mat - (n_periods - k) * 0.5
            # Discount factors using semi-annual compounding
            discount_factors = (1.0 + r_semi[idx]) ** (-2.0 * cf_times)
            pv_coupons = float(np.sum(c_semi[idx] * discount_factors))
            pv_principal = par * ((1.0 + r_semi[idx]) ** (-2.0 * t_mat))
            dirty_price = pv_coupons + pv_principal

            # Subtract accrued interest from the elapsed fraction of the current coupon period
            elapsed_fraction = 1.0 - (2.0 * cf_times[0])
            accrued_interest = max(0.0, elapsed_fraction) * c_semi[idx]
            clean_prices[idx] = dirty_price - accrued_interest

        return clean_prices

    def _compute_noise_std(
        self,
        days_since_last_trade: np.ndarray,
        credit_rating_score: np.ndarray,
        market_volatility_regime: np.ndarray,
        issue_size_cr: np.ndarray,
    ) -> np.ndarray:
        """Compute heteroscedastic price noise standard deviation.

        Scales non-linearly with days_since_last_trade, credit_rating_score,
        issue size, and market_volatility_regime.
        """
        cfg = self.config
        illiquidity_term = cfg.illiquidity_noise_scale * np.sqrt(
            np.log1p(days_since_last_trade) ** 2.2
        )
        rating_term = cfg.rating_noise_scale * np.exp(
            0.28 * (credit_rating_score - 1.0)
        )
        size_factor = np.sqrt(500.0 / np.maximum(issue_size_cr, cfg.min_issue_size_cr))
        regime_multiplier = np.where(
            market_volatility_regime == 1,
            cfg.shock_noise_multiplier,
            1.0,
        )
        interaction = 1.0 + 0.18 * (credit_rating_score - 1.0) * np.log1p(
            days_since_last_trade / 15.0
        )
        return (
            (cfg.base_noise_std + illiquidity_term + rating_term * size_factor)
            * interaction
            * regime_multiplier
        )

    def _simulate_batch(
        self,
        n_samples: int,
        rng: np.random.Generator,
        regime: int,
        bond_id_offset: int = 0,
    ) -> pd.DataFrame:
        """Simulate a single batch of corporate bonds under a specified regime."""
        cfg = self.config
        if regime not in (0, 1):
            raise ValueError(f"regime must be 0 or 1, got {regime}")

        time_to_maturity = rng.uniform(
            cfg.min_maturity_years, cfg.max_maturity_years, size=n_samples
        )
        credit_rating_score = rng.choice(
            np.arange(1, 9, dtype=np.int64),
            size=n_samples,
            p=cfg.rating_probs,
        )
        sector_idx = rng.choice(
            len(cfg.sectors),
            size=n_samples,
            p=cfg.sector_probs,
        )
        sector_arr = np.array([cfg.sectors[i] for i in sector_idx], dtype=object)

        # Issue size skewed toward mid-sized corporate issuances (50 to 5000 INR Cr)
        raw_issue_size = rng.lognormal(mean=6.2, sigma=0.85, size=n_samples)
        issue_size_cr = np.clip(
            raw_issue_size, cfg.min_issue_size_cr, cfg.max_issue_size_cr
        )

        # G-Sec benchmark yield from Nelson-Siegel curve
        gsec_benchmark_yield = self.nelson_siegel_yield(time_to_maturity)

        # Credit and sector spreads (in bps)
        credit_spreads_bps = np.array(
            [cfg.credit_spread_bps[int(r)] for r in credit_rating_score],
            dtype=np.float64,
        )
        sector_spreads_bps = np.array(
            [cfg.sector_spread_bps[str(s)] for s in sector_arr],
            dtype=np.float64,
        )

        # Coupon rate reflects benchmark + credit/sector spread at issuance + idiosyncratic noise
        ideal_coupon = (
            gsec_benchmark_yield
            + (credit_spreads_bps + sector_spreads_bps) / 100.0
            + rng.normal(0.0, 0.55, size=n_samples)
        )
        coupon_rate = np.clip(
            ideal_coupon, cfg.min_coupon_rate, cfg.max_coupon_rate
        )

        # Illiquidity proxy: days_since_last_trade (log-normal, 0 to 180 days)
        if regime == 0:
            mu_illiq = cfg.illiquidity_lognormal_mu_normal
            sigma_illiq = cfg.illiquidity_lognormal_sigma_normal
        else:
            mu_illiq = cfg.illiquidity_lognormal_mu_shock
            sigma_illiq = cfg.illiquidity_lognormal_sigma_shock

        # Lower-rated and smaller issues tend to trade less frequently
        rating_shift = 0.14 * (credit_rating_score - 1.0)
        size_shift = -0.15 * np.log(issue_size_cr / 500.0)
        raw_days = np.exp(
            rng.normal(mu_illiq + rating_shift + size_shift, sigma_illiq, size=n_samples)
        ) - 1.0
        days_since_last_trade = np.clip(
            raw_days, cfg.min_days_since_trade, cfg.max_days_since_trade
        )

        market_volatility_regime = np.full(n_samples, regime, dtype=np.int64)

        # Bid-ask spread (bps) correlated with rating, days_since_last_trade, and regime
        regime_ba_mult = 1.65 if regime == 1 else 1.0
        bid_ask_spread_bps = (
            (8.0 + 4.5 * credit_rating_score + 12.0 * np.log1p(days_since_last_trade))
            * regime_ba_mult
            * np.exp(rng.normal(0.0, 0.18, size=n_samples))
        )
        bid_ask_spread_bps = np.clip(bid_ask_spread_bps, 2.0, 500.0)

        # Illiquidity yield premium (bps)
        illiquidity_premium_bps = (
            cfg.illiquidity_premium_base_bps
            * np.log1p(days_since_last_trade)
            * (1.0 + 0.12 * (credit_rating_score - 1.0))
            * (1.45 if regime == 1 else 1.0)
        )

        # Total discount yield (%)
        total_yield_pct = (
            gsec_benchmark_yield
            + (credit_spreads_bps + sector_spreads_bps + illiquidity_premium_bps) / 100.0
        )

        # True DCF clean price + heteroscedastic market noise
        fair_clean_price = self._compute_dcf_clean_price(
            time_to_maturity=time_to_maturity,
            coupon_rate=coupon_rate,
            annual_yield_pct=total_yield_pct,
        )
        noise_std = self._compute_noise_std(
            days_since_last_trade=days_since_last_trade,
            credit_rating_score=credit_rating_score,
            market_volatility_regime=market_volatility_regime,
            issue_size_cr=issue_size_cr,
        )
        market_noise = rng.normal(0.0, noise_std)
        clean_price = np.maximum(
            fair_clean_price + market_noise, cfg.min_clean_price
        )

        bond_ids = pd.Index(
            [f"BOND_{bond_id_offset + i:06d}" for i in range(n_samples)],
            name="bond_id",
        )

        df = pd.DataFrame(
            {
                "time_to_maturity": np.round(time_to_maturity, 4),
                "coupon_rate": np.round(coupon_rate, 4),
                "credit_rating_score": credit_rating_score,
                "gsec_benchmark_yield": np.round(gsec_benchmark_yield, 4),
                "days_since_last_trade": np.round(days_since_last_trade, 2),
                "bid_ask_spread_bps": np.round(bid_ask_spread_bps, 2),
                "issue_size_cr": np.round(issue_size_cr, 2),
                "sector_risk_factor": pd.Categorical(
                    sector_arr, categories=list(SECTOR_CATEGORIES)
                ),
                "market_volatility_regime": market_volatility_regime,
                "clean_price": np.round(clean_price, 4),
            },
            index=bond_ids,
        )
        return df

    def generate_splits(self, n_samples: int = 6000) -> dict[str, pd.DataFrame]:
        """Generate strictly disjoint train, calibration, test_normal, and test_shock splits.

        Uses independent child RNG streams spawned from `config.random_seed` and
        non-overlapping `bond_id` ranges so there is zero data leakage across splits.
        """
        if n_samples < 20:
            raise ValueError(f"n_samples must be at least 20, got {n_samples}.")

        cfg = self.config
        n_train = int(round(n_samples * cfg.train_frac))
        n_cal = int(round(n_samples * cfg.calibration_frac))
        n_test_normal = int(round(n_samples * cfg.test_normal_frac))
        n_test_shock = n_samples - (n_train + n_cal + n_test_normal)

        seed_seq = np.random.SeedSequence(cfg.random_seed)
        child_seeds = seed_seq.spawn(4)
        rng_train, rng_cal, rng_test_normal, rng_test_shock = [
            np.random.default_rng(s) for s in child_seeds
        ]

        offset = 0
        train_df = self._simulate_batch(n_train, rng_train, regime=0, bond_id_offset=offset)
        offset += n_train
        cal_df = self._simulate_batch(n_cal, rng_cal, regime=0, bond_id_offset=offset)
        offset += n_cal
        test_normal_df = self._simulate_batch(
            n_test_normal, rng_test_normal, regime=0, bond_id_offset=offset
        )
        offset += n_test_normal
        test_shock_df = self._simulate_batch(
            n_test_shock, rng_test_shock, regime=1, bond_id_offset=offset
        )

        return {
            "train": train_df,
            "calibration": cal_df,
            "test_normal": test_normal_df,
            "test_shock": test_shock_df,
        }
