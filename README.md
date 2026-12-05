# YubiValuate-CQR: Illiquid Fixed-Income Valuation & Uncertainty Calibration Engine

Fixed-income valuation and distribution-free uncertainty calibration for illiquid corporate bonds.

## Architecture

1. **Market Simulator (`src/data_generator.py`)**
   Generates strictly disjoint `train` (3,000), `calibration` (1,200), `test_normal` (900), and `test_shock` (900) datasets using a Nelson-Siegel G-Sec yield curve, credit/sector/illiquidity spreads, semi-annual DCF clean pricing (`par = 100.0`), and heteroscedastic noise.
2. **Split CQR Engine (`src/valuation_engine.py`)**
   Trains deterministic LightGBM quantile regressors (median plus 80%, 90%, and 95% bounds) on `train`, calibrates finite-sample non-conformity quantiles `Q_hat` on `calibration`, and applies row-wise rearrangement (`_enforce_monotonicity`) to guarantee zero quantile crossings.
3. **Adaptive Conformal Inference (`src/adaptive_calibrator.py`)**
   Wraps `CQRValuationEngine` with Gibbs & Candes online updates (`alpha_{t+1} = alpha_t + gamma * (target_alpha - err_t)`) to restore coverage during out-of-sample liquidity shocks.

## One-Command Execution (< 3 minutes)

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

### Optional Interactive Workbench (Streamlit)
```bash
make ui
```
Runs `python -m streamlit run src/app.py` for interactive single-bond pricing, nested interval visualization, and ACI shock simulation.

## Repository Structure

```text
.
├── .streamlit/config.toml
├── Dockerfile
├── Makefile
├── pyproject.toml
├── README.md
├── SUBMISSION.md
├── src/
│   ├── __init__.py
│   ├── app.py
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

`python -m src.main` writes:
- `outputs/benchmarks.json`: Point accuracy (`MAE`, `RMSE`, `MAPE`), empirical coverage (`80%`, `90%`, `95%`), `mean_interval_width_90`, `winkler_score_90`, and latency metrics.
- `outputs/audit_report.html`: Self-contained HTML audit tear-sheet with base64-embedded diagnostic charts.
