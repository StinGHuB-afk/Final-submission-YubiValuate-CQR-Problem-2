# Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate Name:** Satyam Tiwari
- **Institution & Roll Identifier:** VIT Bhopal University | 23BCE10608
- **GitHub Repository Link:** https://github.com/StinGHuB-afk/Final-submission-YubiValuate-CQR-Problem-2
- **Target Commit Hash:** [PASTE_COMMIT_SHA_IN_SUBMISSION_FORM]

## 1. Problem Definition
Illiquid corporate bonds trade infrequently, producing stale marks and heteroscedastic valuation uncertainty across credit ratings and volatility regimes. Point-only pricing models hide mark-to-market risk, while uncalibrated quantile regressors under-cover during liquidity shocks. This system outputs calibrated multi-level clean-price intervals with finite-sample coverage guarantees and online shock adaptation.

## 2. Solution Approach with Usecase
A fixed-income risk desk prices a bond book in four steps:
1. Fit multi-quantile LightGBM models on normal-regime trades (`train`).
2. Calibrate non-conformity quantiles `Q_hat` on a disjoint `calibration` split.
3. Score bonds with `predict()` to obtain `point_estimate`, 80%/90%/95% intervals, `uncertainty_bps`, and `liquidity_risk_tier` (`LOW` to `EXTREME`).
4. Stream stress-regime quotes through `AdaptiveConformalWrapper` to prevent under-coverage.
**Trade-off:** Reserving 20% of historical trades for calibration reduces training rows slightly but provides distribution-free finite-sample coverage without Gaussian assumptions.

## 3. User Interface Design
`src/report_generator.py` writes a self-contained HTML audit tear-sheet (`outputs/audit_report.html`) with KPI cells, summary tables, and three embedded base64 PNG charts: Calibration Curve (`test_normal`, `test_shock` Static CQR, `test_shock` Adaptive ACI), Heteroscedastic Interval Width by staleness bucket, and Rolling 50-bond Shock Recovery. `src/main.py` prints a fixed-width CLI table, and `make ui` (`src/app.py`) launches an optional Streamlit blotter workbench.

## 4. System Architecture & Technical Approach
- **Simulator (`src/data_generator.py`):** Simulates 9 bond features from a Nelson-Siegel G-Sec curve, credit/sector/illiquidity spreads, semi-annual DCF clean pricing (`par=100.0`), and heteroscedastic noise across disjoint `SeedSequence` splits.
- **CQR Engine (`src/valuation_engine.py`):** Fits `OneHotEncoder` on `train`, trains deterministic LightGBM quantile models (`0.50` plus `alpha/2`, `1-alpha/2` for 80%/90%/95%), and computes `E_i = max(q_low - y_i, y_i - q_high)` with finite-sample order statistic `ceil((n_cal + 1) * cl) / n_cal`.
- **ACI (`src/adaptive_calibrator.py`):** Updates `alpha_{t+1} = clip(alpha_t + gamma * (target_alpha - err_t), 0.005, 0.50)` sequentially (`gamma=0.05`).

## 5. Invariants, Concurrency & Edge Conditions
Five tests in `tests/test_invariants_and_stress.py` verify:
1. **Uncalibrated Guardrail:** `predict()` before `fit()` or `calibrate()` raises `ValueError`.
2. **OOD & Zero Crossing:** Across 500 extreme OOD bonds (`maturity` 0.05/30y, `days_since_last_trade=365`, `coupon` 0%/25%), zero `NaN`/`Inf` occur and row-wise sorting enforces `lower_95 <= lower_90 <= lower_80 <= point_estimate <= upper_80 <= upper_90 <= upper_95`.
3. **Rating-Tier Ordering:** Mean `interval_width_90` for `credit_rating_score >= 6` exceeds `<= 2`.
4. **Shock Recovery:** ACI maintains `[0.85, 0.95]` coverage on `test_shock`.
5. **Latency SLA:** 1,000-bond batch inference completes under `1.0s` (`n_jobs=1`, `deterministic=True`).

## 6. Empirical Benchmarks & Performance Metrics
Measured on `Windows 11 AMD64`, `Python 3.13.7`, 16-thread CPU (`outputs/benchmarks.json`):
- **Test Normal (Static CQR, n=900):** MAE `1.2070`, RMSE `1.9961`, MAPE `1.230%`, Cov80 `81.00%`, Cov90 `91.11%`, Cov95 `96.11%`, Width90 `5.6315`, Winkler90 `7.6558`.
- **Test Shock (Static CQR, n=900):** MAE `2.7047`, RMSE `4.5135`, Cov80 `56.44%`, Cov90 `70.22%`, Cov95 `81.56%`, Width90 `6.5970`, Winkler90 `22.4798`.
- **Test Shock (Adaptive ACI, n=900):** Cov80 `78.00%`, Cov90 `85.44%`, Cov95 `90.22%`, Width90 `10.3758`, Winkler90 `19.7676`.
- **Latency:** Train+Cal `2.914s`; Single-bond p50/p95/p99 `16.38 / 22.65 / 38.77 ms`; Batch 1k `0.3340s` (`2,994 bonds/s`).

## 7. Trade-Off Analysis & Scalability Limits
Training 7 LightGBM quantile models avoids parametric assumptions and enables multi-level CQR, while scaling linearly with confidence-level count. In ACI, `gamma=0.05` trades moderate interval width (`10.38` vs `6.60`) for shock coverage recovery (`70.22% -> 85.44%`). At 10x scale, per-row Python/sklearn overhead dominates single-bond latency; exporting LightGBM trees to **ONNX Runtime** and caching issuer features in **Redis** removes that bottleneck.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Antigravity IDE and Gemini.
- **Technical Fixes Caught:** (1) Negative `Q_hat` or tail quantile predictions can invert nested intervals, so `_enforce_monotonicity` runs both before conformal scoring and after `Q_hat` adjustment. (2) Docker build initially failed on `python:3.11-slim` because `numpy==2.5.5` requires Python `>=3.12`; updated `Dockerfile` to `python:3.13-slim` with `libgomp1`. (3) `streamlit run src/app.py` raised `ModuleNotFoundError: No module named 'src'` until inserting `Path(__file__).resolve().parent.parent` into `sys.path`.
