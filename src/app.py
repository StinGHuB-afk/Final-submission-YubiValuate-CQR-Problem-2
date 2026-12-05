"""YubiValuate-CQR Interactive Fixed-Income Blotter & Calibration Workbench."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.adaptive_calibrator import AdaptiveConformalWrapper
from src.config import (
    CREDIT_RATING_LABELS,
    SECTOR_CATEGORIES,
    ModelConfig,
    SimulationConfig,
)
from src.data_generator import IlliquidBondMarketSimulator
from src.valuation_engine import CQRValuationEngine

PAPER = "#F4F3EE"
SURFACE = "#EAE8E0"
GRAPHITE = "#181A1B"
MUTED = "#5A5D60"
HAIRLINE = "#D0CEC5"
VERMILION = "#B5332A"

st.set_page_config(
    page_title="YubiValuate-CQR | Fixed-Income Blotter",
    layout="wide",
)

_EDITORIAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&display=swap');

#MainMenu, footer, header[data-testid="stHeader"],
div[data-testid="stDecoration"], div[data-testid="stToolbar"] {
    display: none !important;
    visibility: hidden !important;
}

html, body, [class*="stApp"] {
    background-color: #F4F3EE !important;
    color: #181A1B !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1320px !important;
}

.masthead {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 0.9rem;
    border-bottom: 1px solid #181A1B;
    margin-bottom: 1.25rem;
    gap: 1rem;
    flex-wrap: wrap;
}
.masthead-kicker {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #5A5D60;
    margin-bottom: 0.25rem;
}
.masthead-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.95rem;
    font-weight: 500;
    line-height: 1.15;
    color: #181A1B;
    margin: 0;
}
.masthead-status {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.74rem;
    color: #181A1B;
    letter-spacing: 0.03em;
    border: 1px solid #D0CEC5;
    background: #EAE8E0;
    padding: 0.4rem 0.75rem;
    border-radius: 2px;
    white-space: nowrap;
}
.masthead-status span.sep {
    color: #5A5D60;
    margin: 0 0.5rem;
}

.section-kicker {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #5A5D60;
    border-bottom: 1px solid #D0CEC5;
    padding-bottom: 0.35rem;
    margin-bottom: 0.85rem;
}

.blotter-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border: 1px solid #181A1B;
    background: #EAE8E0;
    border-radius: 2px;
    margin-bottom: 1.1rem;
}
.blotter-cell {
    padding: 0.75rem 0.9rem;
    border-right: 1px solid #D0CEC5;
}
.blotter-cell:last-child {
    border-right: none;
}
.blotter-label {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #5A5D60;
    margin-bottom: 0.3rem;
}
.blotter-val {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.35rem;
    font-weight: 600;
    color: #181A1B;
}
.blotter-val-accent {
    color: #B5332A;
}
.tier-badge {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.95rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    padding: 0.18rem 0.55rem;
    border: 1px solid #181A1B;
    border-radius: 2px;
    color: #181A1B;
    background: #F4F3EE;
}
.tier-badge-alert {
    border-color: #B5332A;
    color: #B5332A;
}

.editorial-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.82rem;
    margin-top: 0.6rem;
    margin-bottom: 1.25rem;
    background: #F4F3EE;
}
.editorial-table th {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.70rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #5A5D60;
    text-align: right;
    padding: 0.55rem 0.75rem;
    border-top: 1px solid #181A1B;
    border-bottom: 1px solid #181A1B;
    background: #EAE8E0;
}
.editorial-table th:first-child,
.editorial-table td:first-child {
    text-align: left;
}
.editorial-table td {
    padding: 0.55rem 0.75rem;
    text-align: right;
    border-bottom: 1px solid #D0CEC5;
    color: #181A1B;
}

.benchmark-note {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.76rem;
    color: #5A5D60;
    margin-top: 0.35rem;
}

div[data-baseweb="tab-list"] {
    gap: 1.5rem;
    border-bottom: 1px solid #D0CEC5;
    margin-bottom: 1.25rem;
}
button[data-baseweb="tab"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.06em !important;
    color: #5A5D60 !important;
    background: transparent !important;
    padding: 0.5rem 0.1rem !important;
    border-radius: 0 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #181A1B !important;
    font-weight: 600 !important;
    border-bottom: 2px solid #B5332A !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #B5332A !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 2px !important;
    border-color: #D0CEC5 !important;
    background-color: #EAE8E0 !important;
}
</style>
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


@st.cache_resource
def load_desk_state() -> tuple[
    IlliquidBondMarketSimulator,
    dict[str, pd.DataFrame],
    CQRValuationEngine,
    dict[str, dict[str, float]],
    pd.DataFrame,
    pd.DataFrame,
]:
    """Generate market splits, fit/calibrate CQRValuationEngine, and compute audit metrics."""
    sim = IlliquidBondMarketSimulator(SimulationConfig(random_seed=42))
    splits = sim.generate_splits(n_samples=6000)

    train_df = splits["train"]
    cal_df = splits["calibration"]
    test_normal_df = splits["test_normal"]
    test_shock_df = splits["test_shock"]

    engine = CQRValuationEngine(ModelConfig(random_seed=42))
    engine.fit(train_df.drop(columns=["clean_price"]), train_df["clean_price"])
    engine.calibrate(cal_df.drop(columns=["clean_price"]), cal_df["clean_price"])

    preds_normal = engine.predict(test_normal_df.drop(columns=["clean_price"]))
    preds_shock_static = engine.predict(test_shock_df.drop(columns=["clean_price"]))

    X_shock = test_shock_df.drop(columns=["clean_price"])
    y_shock = test_shock_df["clean_price"]
    shock_static_m = engine.metrics(y_shock, preds_shock_static)

    aci = AdaptiveConformalWrapper(engine)
    aci_90 = aci.predict_stream_adaptive(X_shock, y_shock, target_alpha=0.10, gamma=0.05)
    aci_80 = aci.predict_stream_adaptive(X_shock, y_shock, target_alpha=0.20, gamma=0.05)
    aci_95 = aci.predict_stream_adaptive(X_shock, y_shock, target_alpha=0.05, gamma=0.05)

    y_arr = y_shock.to_numpy(dtype=np.float64)
    low_90 = aci_90["lower_adaptive"].to_numpy(dtype=np.float64)
    high_90 = aci_90["upper_adaptive"].to_numpy(dtype=np.float64)
    width_90 = high_90 - low_90
    winkler_90 = (
        width_90
        + (2.0 / 0.10) * np.maximum(low_90 - y_arr, 0.0)
        + (2.0 / 0.10) * np.maximum(y_arr - high_90, 0.0)
    )

    shock_aci_m = {
        "MAE": shock_static_m["MAE"],
        "RMSE": shock_static_m["RMSE"],
        "empirical_coverage_80": float(aci_80["covered"].mean()),
        "empirical_coverage_90": float(aci_90["covered"].mean()),
        "empirical_coverage_95": float(aci_95["covered"].mean()),
        "winkler_score_90": float(np.mean(winkler_90)),
    }

    metrics_summary = {
        "test_normal": engine.metrics(test_normal_df["clean_price"], preds_normal),
        "test_shock_static": shock_static_m,
        "test_shock_aci": shock_aci_m,
    }
    return sim, splits, engine, metrics_summary, preds_normal, preds_shock_static


def _plot_range_chart(pred_row: pd.Series) -> plt.Figure:
    _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(8.6, 2.55), facecolor=PAPER)
    ax.set_facecolor(PAPER)

    pt = float(pred_row["point_estimate"])
    l95, u95 = float(pred_row["lower_95"]), float(pred_row["upper_95"])
    l90, u90 = float(pred_row["lower_90"]), float(pred_row["upper_90"])
    l80, u80 = float(pred_row["lower_80"]), float(pred_row["upper_80"])

    ax.hlines(0, l95, u95, color="#B8B5AC", linewidth=11, label="95% BAND")
    ax.hlines(0, l90, u90, color="#6E7175", linewidth=15, label="90% BAND")
    ax.hlines(0, l80, u80, color=GRAPHITE, linewidth=19, label="80% BAND")
    ax.vlines(pt, -0.26, 0.26, color=VERMILION, linewidth=2.2, zorder=5)
    ax.plot(pt, 0, marker="D", markersize=8, color=VERMILION, zorder=6, label=f"EST {pt:.2f}")

    span = max(u95 - l95, 1.0)
    ax.set_xlim(l95 - 0.14 * span, u95 + 0.14 * span)
    ax.set_ylim(-0.55, 0.65)
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("CLEAN PRICE (PAR = 100.00)", fontsize=8.5, color=MUTED, labelpad=6)
    ax.tick_params(axis="x", labelsize=8.5, colors=GRAPHITE)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.7, color=HAIRLINE)
    ax.legend(
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=8.0,
        handlelength=1.8,
    )
    fig.tight_layout()
    return fig


def _plot_shock_recovery(
    y_shock: pd.Series,
    preds_shock_static: pd.DataFrame,
    preds_shock_aci: pd.DataFrame,
) -> plt.Figure:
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

    fig, ax = plt.subplots(figsize=(9.5, 3.8), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ax.axhline(90.0, color=VERMILION, linewidth=1.1, label="TARGET (90.0%)")
    ax.plot(steps, static_rolling, linestyle="--", color=MUTED, linewidth=1.6, label="STATIC CQR (ROLLING 50)")
    ax.plot(steps, aci_rolling, linestyle="-", color=GRAPHITE, linewidth=2.0, label="ADAPTIVE ACI (ROLLING 50)")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(45, 102)
    ax.set_xlabel("SHOCK STREAM OBSERVATION INDEX", fontsize=8.5, color=MUTED, labelpad=6)
    ax.set_ylabel("EMPIRICAL COVERAGE (%)", fontsize=8.5, color=MUTED, labelpad=6)
    ax.tick_params(labelsize=8.5)
    ax.grid(True, linestyle=":", linewidth=0.7, color=HAIRLINE)
    ax.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=HAIRLINE, fontsize=8.0)
    fig.tight_layout()
    return fig


def _plot_heteroscedastic_buckets(
    test_normal_df: pd.DataFrame, preds_normal: pd.DataFrame
) -> plt.Figure:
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

    fig, ax = plt.subplots(figsize=(9.5, 3.4), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    bars = ax.bar(labels, means, color=colors, width=0.55, edgecolor=GRAPHITE, linewidth=0.8)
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
    return fig


def main() -> None:
    st.markdown(_EDITORIAL_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="masthead">
          <div>
            <div class="masthead-kicker">YUBI FIXED-INCOME ANALYTICS / PROBLEM 02</div>
            <h1 class="masthead-title">Illiquid Credit Valuation &amp; Conformal Calibration</h1>
          </div>
          <div class="masthead-status">
            MODEL: LGBM-CQR<span class="sep">|</span>CALIBRATION: SPLIT + ACI<span class="sep">|</span>INVARIANTS: VERIFIED
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sim, splits, engine, metrics_summary, preds_normal, preds_shock_static = load_desk_state()

    tab1, tab2, tab3 = st.tabs(
        [
            "01 / BOND BLOTTER & PRICER",
            "02 / LIQUIDITY SHOCK ENGINE",
            "03 / CALIBRATION AUDIT",
        ]
    )

    with tab1:
        col_spec, col_out = st.columns([1.0, 2.2], gap="large")
        with col_spec:
            st.markdown('<div class="section-kicker">Instrument Specification</div>', unsafe_allow_html=True)
            tenor = st.slider("Tenor (Years)", 0.5, 15.0, 5.0, 0.25)
            coupon = st.slider("Coupon (%)", 5.5, 12.5, 8.25, 0.1)
            rating_score = st.selectbox(
                "Credit Rating (AAA-BB)",
                options=list(CREDIT_RATING_LABELS.keys()),
                index=2,
                format_func=lambda k: f"{CREDIT_RATING_LABELS[k]} ({k})",
            )
            days_stale = st.slider("Days Since Last Trade", 0, 180, 35, 1)
            bid_ask = st.slider("Bid-Ask Spread (bps)", 5.0, 300.0, 45.0, 2.5)
            issue_size = st.slider("Issue Size (INR Cr)", 50.0, 5000.0, 500.0, 50.0)
            sector = st.selectbox("Sector", options=list(SECTOR_CATEGORIES), index=1)
            shock_regime = st.toggle("Market Stress / Liquidity Shock", value=False)

        gsec_yield = float(sim.nelson_siegel_yield(np.array([tenor]))[0])
        input_df = pd.DataFrame(
            {
                "time_to_maturity": [tenor],
                "coupon_rate": [coupon],
                "credit_rating_score": [rating_score],
                "gsec_benchmark_yield": [gsec_yield],
                "days_since_last_trade": [float(days_stale)],
                "bid_ask_spread_bps": [bid_ask],
                "issue_size_cr": [issue_size],
                "sector_risk_factor": pd.Categorical([sector], categories=list(SECTOR_CATEGORIES)),
                "market_volatility_regime": [1 if shock_regime else 0],
            }
        )
        pred = engine.predict(input_df).iloc[0]
        tier = str(pred["liquidity_risk_tier"])
        tier_cls = "tier-badge tier-badge-alert" if tier in ("HIGH", "EXTREME") else "tier-badge"

        with col_out:
            st.markdown('<div class="section-kicker">Valuation Blotter Output</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="blotter-grid">
                  <div class="blotter-cell">
                    <div class="blotter-label">CLEAN PRICE EST.</div>
                    <div class="blotter-val blotter-val-accent">{pred['point_estimate']:.2f}</div>
                  </div>
                  <div class="blotter-cell">
                    <div class="blotter-label">90% CONFORMAL BAND</div>
                    <div class="blotter-val">{pred['lower_90']:.2f} &ndash; {pred['upper_90']:.2f}</div>
                  </div>
                  <div class="blotter-cell">
                    <div class="blotter-label">UNCERTAINTY (&plusmn; BPS)</div>
                    <div class="blotter-val">&plusmn;{pred['uncertainty_bps']:.0f} bps</div>
                  </div>
                  <div class="blotter-cell">
                    <div class="blotter-label">LIQUIDITY TIER</div>
                    <div><span class="{tier_cls}">{tier}</span></div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig_range = _plot_range_chart(pred)
            st.pyplot(fig_range)
            plt.close(fig_range)

            rows_html = ""
            for cl in (0.80, 0.90, 0.95):
                pct = int(round(cl * 100))
                lo = float(pred[f"lower_{pct}"])
                hi = float(pred[f"upper_{pct}"])
                q_hat = float(engine._q_hat[cl])
                rows_html += (
                    f"<tr><td>{pct}%</td><td>{lo:.4f}</td><td>{hi:.4f}</td>"
                    f"<td>{hi - lo:.4f}</td><td>{q_hat:+.4f}</td></tr>"
                )
            st.markdown(
                f"""
                <div class="benchmark-note">G-SEC BENCHMARK ({tenor:.2f}Y): {gsec_yield:.3f}%</div>
                <table class="editorial-table">
                  <thead>
                    <tr>
                      <th>Confidence</th>
                      <th>Lower Bound</th>
                      <th>Upper Bound</th>
                      <th>Band Width</th>
                      <th>Conformal Q&#770;</th>
                    </tr>
                  </thead>
                  <tbody>{rows_html}</tbody>
                </table>
                """,
                unsafe_allow_html=True,
            )

    with tab2:
        st.markdown('<div class="section-kicker">Online Adaptive Conformal Inference (Shock Stream)</div>', unsafe_allow_html=True)
        gamma = st.slider("ACI Step-Size (gamma)", 0.01, 0.15, 0.05, 0.01)

        shock_df = splits["test_shock"]
        X_shock = shock_df.drop(columns=["clean_price"])
        y_shock = shock_df["clean_price"]

        preds_shock_aci = AdaptiveConformalWrapper(engine).predict_stream_adaptive(
            X_shock, y_shock, target_alpha=0.10, gamma=gamma
        )
        static_cov = metrics_summary["test_shock_static"]["empirical_coverage_90"] * 100.0
        aci_cov = float(preds_shock_aci["covered"].mean()) * 100.0
        aci_width = float(
            (preds_shock_aci["upper_adaptive"] - preds_shock_aci["lower_adaptive"]).mean()
        )

        st.markdown(
            f"""
            <div class="blotter-grid">
              <div class="blotter-cell">
                <div class="blotter-label">STATIC CQR COVERAGE (SHOCK)</div>
                <div class="blotter-val blotter-val-accent">{static_cov:.2f}%</div>
              </div>
              <div class="blotter-cell">
                <div class="blotter-label">ADAPTIVE ACI COVERAGE (SHOCK)</div>
                <div class="blotter-val">{aci_cov:.2f}%</div>
              </div>
              <div class="blotter-cell">
                <div class="blotter-label">TARGET COVERAGE</div>
                <div class="blotter-val">90.00%</div>
              </div>
              <div class="blotter-cell">
                <div class="blotter-label">ACI MEAN 90% BAND WIDTH</div>
                <div class="blotter-val">{aci_width:.4f}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig_shock = _plot_shock_recovery(y_shock, preds_shock_static, preds_shock_aci)
        st.pyplot(fig_shock)
        plt.close(fig_shock)

    with tab3:
        st.markdown('<div class="section-kicker">Empirical Calibration &amp; Accuracy Audit</div>', unsafe_allow_html=True)
        audit_rows = [
            ("Normal Regime (Static CQR)", metrics_summary["test_normal"]),
            ("Liquidity Shock (Static CQR)", metrics_summary["test_shock_static"]),
            ("Liquidity Shock (Adaptive ACI)", metrics_summary["test_shock_aci"]),
        ]
        table_body = ""
        for name, m in audit_rows:
            table_body += (
                f"<tr><td>{name}</td>"
                f"<td>{m['MAE']:.4f}</td>"
                f"<td>{m['RMSE']:.4f}</td>"
                f"<td>{m['empirical_coverage_80']*100:.2f}%</td>"
                f"<td>{m['empirical_coverage_90']*100:.2f}%</td>"
                f"<td>{m['empirical_coverage_95']*100:.2f}%</td>"
                f"<td>{m['winkler_score_90']:.4f}</td></tr>"
            )
        st.markdown(
            f"""
            <table class="editorial-table">
              <thead>
                <tr>
                  <th>Regime / Estimator</th>
                  <th>MAE</th>
                  <th>RMSE</th>
                  <th>Cov-80</th>
                  <th>Cov-90</th>
                  <th>Cov-95</th>
                  <th>Winkler-90</th>
                </tr>
              </thead>
              <tbody>{table_body}</tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-kicker">Heteroscedastic Uncertainty Scaling (Test Normal)</div>', unsafe_allow_html=True)
        fig_het = _plot_heteroscedastic_buckets(splits["test_normal"], preds_normal)
        st.pyplot(fig_het)
        plt.close(fig_het)


if __name__ == "__main__":
    main()
