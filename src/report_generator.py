"""Self-contained HTML Calibration & Uncertainty Audit Report generator."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jinja2 import Template

_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Illiquid Bond Valuation &amp; Uncertainty Calibration Audit Report</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
    }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      padding: 2rem;
      line-height: 1.5;
    }
    .container { max-width: 1200px; margin: 0 auto; }
    h1 { color: var(--accent); margin-bottom: 0.25rem; }
    h2 { color: #f8fafc; border-bottom: 1px solid var(--border); padding-bottom: 0.4rem; margin-top: 2rem; }
    .subtitle { color: var(--muted); margin-bottom: 1.5rem; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 1rem;
      margin-bottom: 2rem;
    }
    .kpi {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1rem;
    }
    .kpi-label { font-size: 0.8rem; color: var(--muted); text-transform: uppercase; }
    .kpi-value { font-size: 1.5rem; font-weight: 700; color: var(--accent); margin-top: 0.25rem; }
    table {
      width: 100%;
      border-collapse: collapse;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      margin-bottom: 2rem;
    }
    th, td {
      padding: 0.7rem 0.9rem;
      text-align: right;
      border-bottom: 1px solid var(--border);
    }
    th:first-child, td:first-child { text-align: left; }
    th { background: #0b1220; color: var(--muted); font-size: 0.82rem; text-transform: uppercase; }
    .chart-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 1.25rem;
      margin-bottom: 1.5rem;
    }
    .chart-card img { width: 100%; height: auto; border-radius: 4px; }
    .badge-ok { color: var(--ok); font-weight: 600; }
    .badge-warn { color: var(--warn); font-weight: 600; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Illiquid Corporate Bond Valuation &amp; Uncertainty Calibration Audit</h1>
    <p class="subtitle">
      Conformalized Quantile Regression (LightGBM + Split Conformal) &amp; Adaptive Conformal Inference (ACI)
    </p>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Normal MAE (Price Pts)</div>
        <div class="kpi-value">{{ "%.4f"|format(benchmarks.test_normal.MAE) }}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Normal 90% Coverage</div>
        <div class="kpi-value">{{ "%.2f%%"|format(benchmarks.test_normal.empirical_coverage_90 * 100) }}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Shock 90% Cov (Static vs ACI)</div>
        <div class="kpi-value">
          {{ "%.1f%%"|format(benchmarks.test_shock_static.empirical_coverage_90 * 100) }}
          &rarr;
          {{ "%.1f%%"|format(benchmarks.test_shock_aci.empirical_coverage_90 * 100) }}
        </div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Batch Throughput</div>
        <div class="kpi-value">{{ "%.0f"|format(benchmarks.latency.batch_throughput_bonds_per_sec) }} bonds/s</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Single-Bond p95 Latency</div>
        <div class="kpi-value">{{ "%.2f ms"|format(benchmarks.latency.single_bond_p95_ms) }}</div>
      </div>
    </div>

    <h2>1. Valuation &amp; Uncertainty Metrics Summary</h2>
    <table>
      <thead>
        <tr>
          <th>Regime / Method</th>
          <th>MAE</th>
          <th>RMSE</th>
          <th>MAPE (%)</th>
          <th>Cov 80%</th>
          <th>Cov 90%</th>
          <th>Cov 95%</th>
          <th>Mean Width 90%</th>
          <th>Winkler 90%</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Test Normal (Static CQR)</td>
          <td>{{ "%.4f"|format(benchmarks.test_normal.MAE) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_normal.RMSE) }}</td>
          <td>{{ "%.3f"|format(benchmarks.test_normal.MAPE) }}</td>
          <td>{{ "%.2f%%"|format(benchmarks.test_normal.empirical_coverage_80 * 100) }}</td>
          <td><span class="badge-ok">{{ "%.2f%%"|format(benchmarks.test_normal.empirical_coverage_90 * 100) }}</span></td>
          <td>{{ "%.2f%%"|format(benchmarks.test_normal.empirical_coverage_95 * 100) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_normal.mean_interval_width_90) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_normal.winkler_score_90) }}</td>
        </tr>
        <tr>
          <td>Test Shock (Static CQR)</td>
          <td>{{ "%.4f"|format(benchmarks.test_shock_static.MAE) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_shock_static.RMSE) }}</td>
          <td>{{ "%.3f"|format(benchmarks.test_shock_static.MAPE) }}</td>
          <td>{{ "%.2f%%"|format(benchmarks.test_shock_static.empirical_coverage_80 * 100) }}</td>
          <td><span class="badge-warn">{{ "%.2f%%"|format(benchmarks.test_shock_static.empirical_coverage_90 * 100) }}</span></td>
          <td>{{ "%.2f%%"|format(benchmarks.test_shock_static.empirical_coverage_95 * 100) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_shock_static.mean_interval_width_90) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_shock_static.winkler_score_90) }}</td>
        </tr>
        <tr>
          <td>Test Shock (Adaptive ACI)</td>
          <td>{{ "%.4f"|format(benchmarks.test_shock_aci.MAE) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_shock_aci.RMSE) }}</td>
          <td>{{ "%.3f"|format(benchmarks.test_shock_aci.MAPE) }}</td>
          <td>{{ "%.2f%%"|format(benchmarks.test_shock_aci.empirical_coverage_80 * 100) }}</td>
          <td><span class="badge-ok">{{ "%.2f%%"|format(benchmarks.test_shock_aci.empirical_coverage_90 * 100) }}</span></td>
          <td>{{ "%.2f%%"|format(benchmarks.test_shock_aci.empirical_coverage_95 * 100) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_shock_aci.mean_interval_width_90) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_shock_aci.winkler_score_90) }}</td>
        </tr>
      </tbody>
    </table>

    <h2>2. Latency &amp; Runtime SLA</h2>
    <table>
      <thead>
        <tr>
          <th>Train + Calibrate (s)</th>
          <th>Single p50 (ms)</th>
          <th>Single p95 (ms)</th>
          <th>Single p99 (ms)</th>
          <th>Batch 1,000 Time (s)</th>
          <th>Batch Throughput (bonds/s)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>{{ "%.3f"|format(benchmarks.latency.train_calibrate_sec) }}</td>
          <td>{{ "%.3f"|format(benchmarks.latency.single_bond_p50_ms) }}</td>
          <td>{{ "%.3f"|format(benchmarks.latency.single_bond_p95_ms) }}</td>
          <td>{{ "%.3f"|format(benchmarks.latency.single_bond_p99_ms) }}</td>
          <td>{{ "%.4f"|format(benchmarks.latency.batch_1000_sec) }}</td>
          <td>{{ "%.1f"|format(benchmarks.latency.batch_throughput_bonds_per_sec) }}</td>
        </tr>
      </tbody>
    </table>

    <h2>3. Diagnostic Visualizations</h2>
    <div class="chart-card">
      <h3>Calibration Curve: Target vs. Empirical Coverage</h3>
      <img src="data:image/png;base64,{{ chart_calibration }}" alt="Calibration Curve" />
    </div>
    <div class="chart-card">
      <h3>Heteroscedastic Uncertainty Scaling: Days Since Last Trade vs. 90% Interval Width</h3>
      <img src="data:image/png;base64,{{ chart_heteroscedastic }}" alt="Heteroscedastic Uncertainty Scaling" />
    </div>
    <div class="chart-card">
      <h3>Liquidity Shock Recovery: Rolling 50-Bond Coverage (ACI vs. Static CQR)</h3>
      <img src="data:image/png;base64,{{ chart_shock_recovery }}" alt="Liquidity Shock Recovery" />
    </div>
  </div>
</body>
</html>
"""


def _fig_to_base64(fig: plt.Figure) -> str:
    """Serialize a Matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _plot_calibration_curve(benchmarks: dict[str, Any]) -> str:
    """Plot target coverage (80%, 90%, 95%) vs empirical coverage across regimes."""
    targets = np.array([0.80, 0.90, 0.95]) * 100.0
    normal_cov = np.array([
        benchmarks["test_normal"]["empirical_coverage_80"],
        benchmarks["test_normal"]["empirical_coverage_90"],
        benchmarks["test_normal"]["empirical_coverage_95"],
    ]) * 100.0
    shock_static_cov = np.array([
        benchmarks["test_shock_static"]["empirical_coverage_80"],
        benchmarks["test_shock_static"]["empirical_coverage_90"],
        benchmarks["test_shock_static"]["empirical_coverage_95"],
    ]) * 100.0
    shock_aci_cov = np.array([
        benchmarks["test_shock_aci"]["empirical_coverage_80"],
        benchmarks["test_shock_aci"]["empirical_coverage_90"],
        benchmarks["test_shock_aci"]["empirical_coverage_95"],
    ]) * 100.0

    fig, ax = plt.subplots(figsize=(8.5, 4.5), facecolor="#1e293b")
    ax.set_facecolor("#0f172a")
    ax.plot(targets, targets, "--", color="#94a3b8", linewidth=1.5, label="Ideal Calibration (y = x)")
    ax.plot(targets, normal_cov, "o-", color="#38bdf8", linewidth=2.4, markersize=7, label="Test Normal (Static CQR)")
    ax.plot(targets, shock_static_cov, "s-", color="#f59e0b", linewidth=2.4, markersize=7, label="Test Shock (Static CQR)")
    ax.plot(targets, shock_aci_cov, "^-", color="#22c55e", linewidth=2.4, markersize=7, label="Test Shock (Adaptive ACI)")

    ax.set_xlabel("Target Confidence Level (%)", color="#e2e8f0")
    ax.set_ylabel("Empirical Coverage (%)", color="#e2e8f0")
    ax.set_title("Conformal Calibration Curve Across Market Regimes", color="#f8fafc", pad=10)
    ax.set_xticks(targets)
    ax.set_ylim(55, 100)
    ax.grid(True, linestyle=":", alpha=0.35, color="#64748b")
    ax.tick_params(colors="#cbd5e1")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")
    return _fig_to_base64(fig)


def _plot_heteroscedastic_scaling(
    test_normal_df: pd.DataFrame, preds_normal: pd.DataFrame
) -> str:
    """Plot days_since_last_trade vs interval_width_90 grouped by credit quality."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5), facecolor="#1e293b")
    ax.set_facecolor("#0f172a")

    days = test_normal_df["days_since_last_trade"].to_numpy(dtype=float)
    widths = preds_normal["interval_width_90"].to_numpy(dtype=float)
    ratings = test_normal_df["credit_rating_score"].to_numpy(dtype=int)

    high_grade = ratings <= 3
    mid_grade = (ratings >= 4) & (ratings <= 5)
    low_grade = ratings >= 6

    ax.scatter(days[high_grade], widths[high_grade], s=18, alpha=0.55, color="#38bdf8", label="AAA to AA (Score 1-3)")
    ax.scatter(days[mid_grade], widths[mid_grade], s=20, alpha=0.60, color="#f59e0b", label="A+ to A (Score 4-5)")
    ax.scatter(days[low_grade], widths[low_grade], s=24, alpha=0.70, color="#ef4444", label="BBB+ to BB (Score 6-8)")

    # Binned mean trend line
    bins = np.linspace(0.0, 180.0, 10)
    bin_idx = np.digitize(days, bins)
    bin_centers = []
    bin_means = []
    for b in range(1, len(bins)):
        mask = bin_idx == b
        if np.any(mask):
            bin_centers.append(float(np.mean(days[mask])))
            bin_means.append(float(np.mean(widths[mask])))
    if bin_centers:
        ax.plot(bin_centers, bin_means, "w-", linewidth=2.2, label="Binned Mean Width")

    ax.set_xlabel("Days Since Last Trade (Illiquidity Proxy)", color="#e2e8f0")
    ax.set_ylabel("90% Prediction Interval Width (Price Pts)", color="#e2e8f0")
    ax.set_title("Heteroscedastic Uncertainty Scaling by Staleness & Credit Rating", color="#f8fafc", pad=10)
    ax.grid(True, linestyle=":", alpha=0.35, color="#64748b")
    ax.tick_params(colors="#cbd5e1")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")
    return _fig_to_base64(fig)


def _plot_shock_recovery(
    y_shock: pd.Series,
    preds_shock_static: pd.DataFrame,
    preds_shock_aci: pd.DataFrame,
) -> str:
    """Plot rolling 50-bond coverage on test_shock for Static CQR vs Adaptive ACI."""
    y_arr = y_shock.to_numpy(dtype=float)
    static_cov = (
        (y_arr >= preds_shock_static["lower_90"].to_numpy(dtype=float))
        & (y_arr <= preds_shock_static["upper_90"].to_numpy(dtype=float))
    )
    static_rolling = (
        pd.Series(static_cov, dtype=float).rolling(window=50, min_periods=1).mean().to_numpy()
        * 100.0
    )
    aci_rolling = preds_shock_aci["rolling_coverage_50"].to_numpy(dtype=float) * 100.0
    steps = np.arange(1, len(y_arr) + 1)

    fig, ax = plt.subplots(figsize=(8.5, 4.5), facecolor="#1e293b")
    ax.set_facecolor("#0f172a")
    ax.axhline(90.0, linestyle="--", color="#94a3b8", linewidth=1.5, label="Target Coverage (90%)")
    ax.plot(steps, static_rolling, color="#f59e0b", linewidth=2.0, label="Static CQR (Rolling 50)")
    ax.plot(steps, aci_rolling, color="#22c55e", linewidth=2.2, label="Adaptive ACI (Rolling 50)")

    ax.set_xlabel("Sequential Bond Quote Index (Shock Regime)", color="#e2e8f0")
    ax.set_ylabel("Rolling 50-Bond Coverage (%)", color="#e2e8f0")
    ax.set_title("Out-of-Sample Liquidity Shock Recovery (ACI vs. Static CQR)", color="#f8fafc", pad=10)
    ax.set_ylim(45, 102)
    ax.grid(True, linestyle=":", alpha=0.35, color="#64748b")
    ax.tick_params(colors="#cbd5e1")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")
    return _fig_to_base64(fig)


def generate_audit_report(
    benchmarks: dict[str, Any],
    test_normal_df: pd.DataFrame,
    preds_normal: pd.DataFrame,
    y_shock: pd.Series,
    preds_shock_static: pd.DataFrame,
    preds_shock_aci: pd.DataFrame,
    output_path: Path | str = Path("outputs/audit_report.html"),
) -> Path:
    """Render and write a self-contained HTML Calibration & Uncertainty Audit Report."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chart_calibration = _plot_calibration_curve(benchmarks)
    chart_heteroscedastic = _plot_heteroscedastic_scaling(test_normal_df, preds_normal)
    chart_shock_recovery = _plot_shock_recovery(
        y_shock, preds_shock_static, preds_shock_aci
    )

    html = Template(_REPORT_TEMPLATE).render(
        benchmarks=benchmarks,
        chart_calibration=chart_calibration,
        chart_heteroscedastic=chart_heteroscedastic,
        chart_shock_recovery=chart_shock_recovery,
    )
    out_path.write_text(html, encoding="utf-8")
    return out_path
