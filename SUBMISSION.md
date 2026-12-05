# Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate Name:** Satyam Tiwari
- **Institution & Roll Identifier:** VIT Bhopal University | 23BCE10608
- **GitHub Repository Link:** https://github.com/StinGHuB-afk/Final-submission-YubiValuate-CQR-Problem-2
- **Target Commit Hash:** [PASTE_COMMIT_SHA_IN_SUBMISSION_FORM]

## 1. Problem Definition
Illiquid corporate bonds trade infrequently, creating stale price marks and wide, heteroscedastic valuation uncertainty across credit tiers and volatility regimes. Point-only pricing models fail to quantify mark-to-market risk, while uncalibrated quantile regressors under-cover during market liquidity shocks. This system delivers calibrated, multi-level clean-price prediction intervals with finite-sample coverage guarantees and online shock adaptation.

## 2. Solution Approach with Usecase
A fixed-income risk desk prices a bond portfolio through a four-step workflow:
1. Fit multi-quantile LightGBM models on historical normal-regime trades (`train`).
2. Calibrate non-conformity quantiles `Q_hat` on a disjoint `calibration` split.
3. Score new bonds with `predict()`, receiving `point_estimate`, nested 80%/90%/95% intervals, `uncertainty_bps`, and `liquidity_risk_tier` (`LOW` to `EXTREME`).
4. Stream live quotes through `AdaptiveConformalWrapper` during stress regimes to prevent under-coverage.
**Trade-off:** Splitting 20% of data for conformal calibration slightly reduces training sample count but buys distribution-free finite-sample coverage without parametric Gaussian assumptions.

## 3. User Interface Design
`src/report_generator.py` compiles a self-contained HTML Calibration & Uncertainty Audit Report (`outputs/audit_report.html`) with KPI cards, metrics tables, and three embedded base64 PNG charts: (a) Calibration Curve across `test_normal`, `test_shock` (Static CQR), and `test_shock` (Adaptive ACI); (b) Heteroscedastic Uncertainty Scaling (`days_since_last_trade` vs. `interval_width_90` by rating tier); and (c) Liquidity Shock Recovery (rolling 50-bond coverage). `src/main.py` also prints a formatted CLI summary table.

## 4. System Architecture & Technical Approach
- **Simulator (`src/data_generator.py`):** Models 9 features using a Nelson-Siegel G-Sec curve, credit/sector/illiquidity spreads, semi-annual DCF clean pricing (`par=100.0`), and non-linear heteroscedastic noise across disjoint `SeedSequence` splits.
- **CQR Engine (`src/valuation_engine.py`):** Fits `OneHotEncoder` on `train`, trains deterministic LightGBM quantile models (`0.50` plus `alpha/2`, `1-alpha/2` for 80%/90%/95%), and computes `E_i = max(q_low - y_i, y_i - q_high)` with finite-sample quantile `ceil((n_cal + 1) * (1 - alpha)) / n_cal`.
- **ACI (`src/adaptive_calibrator.py`):** Updates `alpha_{t+1} = clip(alpha_t + gamma * (target_alpha - err_t), 0.005, 0.50)` sequentially (`gamma=0.05`).

## 5. Invariants, Concurrency & Edge Conditions
Five automated invariants in `tests/test_invariants_and_stress.py` enforce:
1. **Uncalibrated Guardrail:** `predict()` before `fit()`/`calibrate()` raises `ValueError`.
2. **OOD & Zero Quantile Crossing:** On 500 extreme OOD bonds (`maturity` 0.05/30y, `days_since_last_trade=365`, `coupon` 0%/25%), zero `NaN`/`Inf` occur and row-wise rearrangement guarantees `lower_95 <= lower_90 <= lower_80 <= point_estimate <= upper_80 <= upper_90 <= upper_95`.
3. **Rating-Tier Ordering:** Mean `interval_width_90` for `credit_rating_score >= 6` strictly exceeds `<= 2`.
4. **Shock Recovery:** ACI maintains `[0.85, 0.95]` coverage on `test_shock`.
5. **Latency SLA:** 1,000-bond batch inference completes under `1.0s` (`n_jobs=1`, `deterministic=True`).

## 6. Empirical Benchmarks & Performance Metrics
Measured on `Windows 11 AMD64`, `Python 3.13.7`, 16-thread CPU (`outputs/benchmarks.json`):
- **Test Normal (Static CQR, n=900):** MAE `1.2070`, RMSE `1.9961`, MAPE `1.230%`, Cov80 `81.00%`, Cov90 `91.11%`, Cov95 `96.11%`, Mean Width90 `5.6315`, Winkler90 `7.6558`.
- **Test Shock (Static CQR, n=900):** MAE `2.7047`, RMSE `4.5135`, Cov80 `56.44%`, Cov90 `70.22%`, Cov95 `81.56%`, Mean Width90 `6.5970`, Winkler90 `22.4798`.
- **Test Shock (Adaptive ACI, n=900):** Cov80 `78.00%`, Cov90 `85.44%`, Cov95 `90.22%`, Mean Width90 `10.3758`, Winkler90 `19.7676`.
- **Latency:** Train+Calibrate `1.301s`; Single-bond p50/p95/p99 `6.78 / 8.56 / 11.46 ms`; Batch 1,000 bonds `0.1548s` (`6,458 bonds/s`).

## 7. Trade-Off Analysis & Scalability Limits
Using 7 separate LightGBM quantile models avoids distributional assumptions and supports multi-level CQR, at the cost of linear model-count scaling. In ACI, `gamma=0.05` balances rapid shock recovery (`70.22% -> 85.44%` on 90% coverage) against width volatility. At 10x scale, Python/sklearn per-row preprocessing (`~6.78 ms` p50) becomes the single-bond bottleneck; remediation is exporting LightGBM trees to **ONNX Runtime** and caching static issuer features in **Redis**.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Antigravity IDE and Gemini.
- **Issue Caught & Fixed:** During `CQRValuationEngine` design, applying split conformal `Q_hat` adjustments post-hoc or predicting extreme OOD tail quantiles can invert nested bounds (`lower_80 < lower_90` or `q_low > point_estimate`). We added row-wise quantile rearrangement (`_enforce_monotonicity`) both before conformal scoring and after adding/subtracting `Q_hat`, guaranteeing zero quantile crossings across all 15 tests. Additionally, `libgomp1` was explicitly added to `Dockerfile` for LightGBM compatibility on `python:3.13-slim`.
