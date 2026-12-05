# YubiValuate-CQR: Illiquid Fixed-Income Valuation & Uncertainty Calibration Engine

Production-grade fixed-income valuation and distribution-free uncertainty quantification engine for illiquid Indian corporate bonds.

## Architecture Overview

1. **Nelson-Siegel DCF + Heteroscedastic Market Simulator (`src/data_generator.py`)**
   Generates strictly disjoint `train` (3,000), `calibration` (1,200), `test_normal` (900), and out-of-sample `test_shock` (900) bond datasets using a Nelson-Siegel G-Sec yield curve, credit/sector/illiquidity spreads, semi-annual DCF clean pricing, and non-linear heteroscedastic noise.
2. **Multi-Quantile LightGBM + Split CQR (`src/valuation_engine.py`)**
   Trains deterministic LightGBM quantile regressors (median + 80%, 90%, and 95% bounds) on `train`, applies finite-sample split conformal calibration on `calibration`, and enforces zero quantile crossings via post-processing rearrangement (`_enforce_monotonicity()`).
3. **Adaptive Conformal Inference (`src/adaptive_calibrator.py`)**
   Wraps `CQRValuationEngine` with Gibbs & Candès online Adaptive Conformal Inference (`alpha_{t+1} = alpha_t + gamma * (target_alpha - err_t)`) to restore target coverage during out-of-sample liquidity shocks.

## One-Command Execution (Completes in < 3 minutes)

### Docker
```bash
docker build -t yubi-valuate . && docker run --rm -v "$(pwd)/outputs:/app/outputs" yubi-valuate
```

### Local
```bash
make run
```
Or directly:
```bash
pytest -v && python -m src.main
```

## Repository Structure

```text
.
├── Dockerfile
├── Makefile
├── pyproject.toml
├── README.md
├── SUBMISSION.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_generator.py
│   ├── valuation_engine.py
│   ├── adaptive_calibrator.py
│   ├── report_generator.py
│   └── main.py
└── tests/
    ├── __init__.py
    ├── test_data_generator.py
    ├── test_valuation_engine.py
    └── test_invariants_and_stress.py
```

## Output Artifacts

Running `python -m src.main` generates:
- `outputs/benchmarks.json`: Exact point accuracy (`MAE`, `RMSE`, `MAPE`), empirical coverage (`80%`, `90%`, `95%`), `mean_interval_width_90`, `winkler_score_90`, and latency/throughput metrics.
- `outputs/audit_report.html`: Self-contained HTML Calibration & Uncertainty Audit Report with embedded base64 diagnostic charts (Calibration Curve, Heteroscedastic Uncertainty Scaling, and Liquidity Shock Recovery).
