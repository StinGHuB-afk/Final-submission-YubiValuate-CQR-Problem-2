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

PAPER = "#F4F3EE"
SURFACE = "#EAE8E0"
GRAPHITE = "#181A1B"
MUTED = "#5A5D60"
HAIRLINE = "#D0CEC5"
VERMILION = "#B5332A"

_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>YubiValuate-CQR | Calibration &amp; Uncertainty Audit</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&display=swap" rel="stylesheet" />
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      background: #F4F3EE;
      color: #181A1B;
      margin: 0;
      padding: 2rem;
      line-height: 1.45;
    }
    .container { max-width: 1120px; margin: 0 auto; }
    .masthead {
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      padding-bottom: 0.9rem;
      border-bottom: 1px solid #181A1B;
      margin-bottom: 1.5rem;
      gap: 1rem;
      flex-wrap: wrap;
    }
    .kicker {
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 0.10em;
      text-transform: uppercase;
      color: #5A5D60;
      margin-bottom: 0.25rem;
    }
    h1 {
      font-family: 'Newsreader', Georgia, serif;
      font-size: 1.9rem;
      font-weight: 500;
      margin: 0;
      color: #181A1B;
    }
    .meta-strip {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 0.74rem;
      background: #EAE8E0;
      border: 1px solid #D0CEC5;
      padding: 0.4rem 0.7rem;
      border-radius: 2px;
      color: #181A1B;
    }
    h2 {
      font-family: 'IBM Plex Sans', sans-serif;
      font-size: 0.76rem;
      font-weight: 600;
      letter-spacing: 0.09em;
      text-transform: uppercase;
      color: #5A5D60;
      border-bottom: 1px solid #D0CEC5;
      padding-bottom: 0.35rem;
      margin: 1.75rem 0 0.85rem;
    }
    .blotter-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      border: 1px solid #181A1B;
      background: #EAE8E0;
      border-radius: 2px;
      margin-bottom: 1.5rem;
    }
    .blotter-cell {
      padding: 0.75rem 0.85rem;
      border-right: 1px solid #D0CEC5;
    }
    .blotter-cell:last-child { border-right: none; }
    .blotter-label {
      font-size: 0.67rem;
      font-weight: 600;
      letter-spacing: 0.07em;
      text-transform: uppercase;
      color: #5A5D60;
      margin-bottom: 0.25rem;
    }
    .blotter-val {
      font-family: 'IBM Plex Mono', monospace;
      font-variant-numeric: tabular-nums;
      font-size: 1.25rem;
      font-weight: 600;
      color: #181A1B;
    }
    .blotter-accent { color: #B5332A; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-family: 'IBM Plex Mono', monospace;
      font-variant-numeric: tabular-nums;
      font-size: 0.82rem;
      margin-bottom: 1.5rem;
      background: #F4F3EE;
    }
    th, td {
      padding: 0.55rem 0.75rem;
      text-align: right;
      border-bottom: 1px solid #D0CEC5;
    }
    th:first-child, td:first-child { text-align: left; }
    th {
      font-family: 'IBM Plex Sans', sans-serif;
      font-size: 0.70rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: #5A5D60;
      background: #EAE8E0;
      border-top: 1px solid #181A1B;
      border-bottom: 1px solid #181A1B;
    }
    .alert-val { color: #B5332A; font-weight: 600; }
    .chart-frame {
      background: #F4F3EE;
      border: 1px solid #D0CEC5;
      border-radius: 2px;
      padding: 1rem;
      margin-bottom: 1.25rem;
      page-break-inside: avoid;
    }
    .chart-title {
      font-family: 'IBM Plex Sans', sans-serif;
      font-size: 0.76rem;
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: #181A1B;
      margin: 0 0 0.65rem 0;
    }
    .chart-frame img { width: 100%; height: auto; display: block; }
    @media print {
      body { padding: 0.5in; }
      .chart-frame { break-inside: avoid; }
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="masthead">
      <div>
        <div class="kicker">YUBI FIXED-INCOME ANALYTICS / PROBLEM 02</div>
        <h1>Calibration &amp; Uncertainty Audit Tear-Sheet</h1>
      </div>
      <div class="meta-strip">MODEL: LGBM-CQR | CALIBRATION: SPLIT + ACI | SEED: 42</div>
    </div>

    <div class="blotter-grid">
      <div class="blotter-cell">
        <div class="blotter-label">NORMAL MAE</div>
        <div class="blotter-val">{{ "%.4f"|format(benchmarks.test_normal.MAE) }}</div>
      </div>
      <div class="blotter-cell">
        <div class="blotter-label">NORMAL 90% COV</div>
        <div class="blotter-val">{{ "%.2f%%"|format(benchmarks.test_normal.empirical_coverage_90 * 100) }}</div>
      </div>
      <div class="blotter-cell">
        <div class="blotter-label">SHOCK STATIC COV</div>
        <div class="blotter-val blotter-accent">{{ "%.2f%%"|format(benchmarks.test_shock_static.empirical_coverage_90 * 100) }}</div>
      </div>
      <div class="blotter-cell">
        <div class="blotter-label">SHOCK ACI COV</div>
        <div class="blotter-val">{{ "%.2f%%"|format(benchmarks.test_shock_aci.empirical_coverage_90 * 100) }}</div>
      </div>
      <div class="blotter-cell">
        <div class="blotter-label">BATCH THROUGHPUT</div>
        <div class="blotter-val">{{ "%.0f"|format(benchmarks.latency.batch_throughput_bonds_per_sec) }}/s</div>
      </div>
    </div>

    <h2>1. Valuation &amp; Uncertainty Metrics</h2>
    <table>
      <thead>
        <tr>
          <th>Regime / Estimator</th>
          <th>MAE</th>
          <th>RMSE</th>
          <th>MAPE (%)</th>
          <th>Cov-80</th>
          <th>Cov-90</th>
          <th>Cov-95</th>
          <th>Width-90</th>
          <th>Winkler-90</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Test Normal (Static CQR)</td>
          <td>{{ "%.4f"|format(benchmarks.test_normal.MAE) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_normal.RMSE) }}</td>
          <td>{{ "%.3f"|format(benchmarks.test_normal.MAPE) }}</td>
          <td>{{ "%.2f%%"|format(benchmarks.test_normal.empirical_coverage_80 * 100) }}</td>
          <td>{{ "%.2f%%"|format(benchmarks.test_normal.empirical_coverage_90 * 100) }}</td>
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
          <td class="alert-val">{{ "%.2f%%"|format(benchmarks.test_shock_static.empirical_coverage_90 * 100) }}</td>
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
          <td>{{ "%.2f%%"|format(benchmarks.test_shock_aci.empirical_coverage_90 * 100) }}</td>
          <td>{{ "%.2f%%"|format(benchmarks.test_shock_aci.empirical_coverage_95 * 100) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_shock_aci.mean_interval_width_90) }}</td>
          <td>{{ "%.4f"|format(benchmarks.test_shock_aci.winkler_score_90) }}</td>
        </tr>
      </tbody>
    </table>

    <h2>2. Latency &amp; Throughput</h2>
    <table>
      <thead>
        <tr>
          <th>Train + Calibrate (s)</th>
          <th>Single p50 (ms)</th>
          <th>Single p95 (ms)</th>
          <th>Single p99 (ms)</th>
          <th>Batch 1,000 (s)</th>
          <th>Throughput (bonds/s)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>{{ "%.3f"|format(benchmarks.latency.train_calibrate_sec) }}</td>
          <td>{{ "%.2f"|format(benchmarks.latency.single_bond_p50_ms) }}</td>
          <td>{{ "%.2f"|format(benchmarks.latency.single_bond_p95_ms) }}</td>
          <td>{{ "%.2f"|format(benchmarks.latency.single_bond_p99_ms) }}</td>
          <td>{{ "%.4f"|format(benchmarks.latency.batch_1000_sec) }}</td>
          <td>{{ "%.0f"|format(benchmarks.latency.batch_throughput_bonds_per_sec) }}</td>
        </tr>
      </tbody>
    </table>

    <h2>3. Diagnostic Charts</h2>
    <div class="chart-frame">
      <div class="chart-title">Calibration Curve: Target vs. Empirical Coverage</div>
      <img src="data:image/png;base64,{{ chart_calibration }}" alt="Calibration Curve" />
    </div>
    <div class="chart-frame">
      <div class="chart-title">Heteroscedastic Uncertainty Scaling: Days Since Last Trade vs. 90% Interval Width</div>
      <img src="data:image/png;base64,{{ chart_heteroscedastic }}" alt="Heteroscedastic Uncertainty Scaling" />
    </div>
    <div class="chart-frame">
      <div class="chart-title">Liquidity Shock Recovery: Rolling 50-Bond Coverage (ACI vs. Static CQR)</div>
      <img src="data:image/png;base64,{{ chart_shock_recovery }}" alt="Liquidity Shock Recovery" />
    </div>
  </div>
</body>
</html>
"""


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "monospace",
            "axes.edgecolor": GRAPHITE,
            "axes.linewidth": 0.8,
            "xtick.color": GRAPHITE,
            "ytick.color": GRAPHITE,
            "text.color": GRAPHITE,
        }
    )


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _plot_calibration_curve(benchmarks: dict[str, Any]) -> str:
    _configure_matplotlib()
    targets = np.array([80.0, 90.0, 95.0])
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

    fig, ax = plt.subplots(figsize=(8.5, 4.0), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ax.plot(targets, targets, "-", color=VERMILION, linewidth=1.2, label="IDEAL (Y = X)")
    ax.plot(targets, normal_cov, "o-", color=GRAPHITE, linewidth=2.0, markersize=6, label="TEST NORMAL (STATIC CQR)")
    ax.plot(targets, shock_static_cov, "s--", color=MUTED, linewidth=1.6, markersize=5, label="TEST SHOCK (STATIC CQR)")
    ax.plot(targets, shock_aci_cov, "^-", color=GRAPHITE, linewidth=1.6, markersize=6, markerfacecolor=PAPER, label="TEST SHOCK (ADAPTIVE ACI)")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks(targets)
    ax.set_ylim(50, 100)
    ax.set_xlabel("TARGET CONFIDENCE LEVEL (%)", fontsize=8.5, color=MUTED, labelpad=6)
    ax.set_ylabel("EMPIRICAL COVERAGE (%)", fontsize=8.5, color=MUTED, labelpad=6)
    ax.tick_params(labelsize=8.5)
    ax.grid(True, linestyle=":", linewidth=0.7, color=HAIRLINE)
    ax.legend(frameon=True, facecolor=SURFACE, edgecolor=HAIRLINE, fontsize=8.0)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_heteroscedastic_scaling(
    test_normal_df: pd.DataFrame, preds_normal: pd.DataFrame
) -> str:
    _configure_matplotlib()
    days = test_normal_df["days_since_last_trade"].to_numpy(dtype=float)
    widths = preds_normal["interval_width_90"].to_numpy(dtype=float)

    bins = [0.0, 5.0, 15.0, 30.0, 60.0, 90.0, 180.01]
    labels = ["0-5d", "5-15d", "15-30d", "30-60d", "60-90d", ">90d"]
    means = []
    for i in range(len(bins) - 1):
        mask = (days >= bins[i]) & (days < bins[i + 1])
        means.append(float(np.mean(widths[mask])) if np.any(mask) else 0.0)

    colors = [GRAPHITE, GRAPHITE, GRAPHITE, GRAPHITE, GRAPHITE, VERMILION]

    fig, ax = plt.subplots(figsize=(8.5, 3.8), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    bars = ax.bar(labels, means, color=colors, width=0.52, edgecolor=GRAPHITE, linewidth=0.8)
    for bar, val in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.12,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=GRAPHITE,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(means) * 1.18 if means else 1.0)
    ax.set_xlabel("DAYS SINCE LAST TRADE BUCKET", fontsize=8.5, color=MUTED, labelpad=6)
    ax.set_ylabel("MEAN 90% INTERVAL WIDTH", fontsize=8.5, color=MUTED, labelpad=6)
    ax.tick_params(labelsize=8.5)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.7, color=HAIRLINE)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _plot_shock_recovery(
    y_shock: pd.Series,
    preds_shock_static: pd.DataFrame,
    preds_shock_aci: pd.DataFrame,
) -> str:
    _configure_matplotlib()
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

    fig, ax = plt.subplots(figsize=(8.5, 3.8), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ax.axhline(90.0, color=VERMILION, linewidth=1.2, label="TARGET (90.0%)")
    ax.plot(steps, static_rolling, linestyle="--", color=MUTED, linewidth=1.6, label="STATIC CQR (ROLLING 50)")
    ax.plot(steps, aci_rolling, linestyle="-", color=GRAPHITE, linewidth=2.0, label="ADAPTIVE ACI (ROLLING 50)")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(45, 102)
    ax.set_xlabel("SHOCK STREAM OBSERVATION INDEX", fontsize=8.5, color=MUTED, labelpad=6)
    ax.set_ylabel("ROLLING 50-BOND COVERAGE (%)", fontsize=8.5, color=MUTED, labelpad=6)
    ax.tick_params(labelsize=8.5)
    ax.grid(True, linestyle=":", linewidth=0.7, color=HAIRLINE)
    ax.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=HAIRLINE, fontsize=8.0)
    fig.tight_layout()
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
    """Render a self-contained HTML calibration audit tear-sheet."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    html = Template(_REPORT_TEMPLATE).render(
        benchmarks=benchmarks,
        chart_calibration=_plot_calibration_curve(benchmarks),
        chart_heteroscedastic=_plot_heteroscedastic_scaling(test_normal_df, preds_normal),
        chart_shock_recovery=_plot_shock_recovery(
            y_shock, preds_shock_static, preds_shock_aci
        ),
    )
    out_path.write_text(html, encoding="utf-8")
    return out_path
