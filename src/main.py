"""End-to-end CLI benchmark runner and audit report generator."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.adaptive_calibrator import AdaptiveConformalWrapper
from src.config import ModelConfig, SimulationConfig
from src.data_generator import IlliquidBondMarketSimulator
from src.report_generator import generate_audit_report
from src.valuation_engine import CQRValuationEngine


def _evaluate_aci_shock(
    engine: CQRValuationEngine,
    X_shock: pd.DataFrame,
    y_shock: pd.Series,
    static_metrics: dict[str, float],
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate AdaptiveConformalWrapper across 80%, 90%, and 95% confidence levels."""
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

    aci_metrics = {
        "MAE": static_metrics["MAE"],
        "RMSE": static_metrics["RMSE"],
        "MAPE": static_metrics["MAPE"],
        "empirical_coverage_80": float(aci_80["covered"].mean()),
        "empirical_coverage_90": float(aci_90["covered"].mean()),
        "empirical_coverage_95": float(aci_95["covered"].mean()),
        "mean_interval_width_90": float(np.mean(width_90)),
        "winkler_score_90": float(np.mean(winkler_90)),
    }
    return aci_metrics, aci_90


def _benchmark_latency(
    engine: CQRValuationEngine, X_sample: pd.DataFrame
) -> dict[str, float]:
    """Benchmark single-bond p50/p95/p99 latency and 1,000-bond batch throughput."""
    # Single-bond sequential latency over 200 calls
    latencies_ms: list[float] = []
    n_rows = len(X_sample)
    for i in range(200):
        row = X_sample.iloc[[i % n_rows]]
        t0 = time.perf_counter()
        _ = engine.predict(row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Batch throughput on 1,000 bonds
    X_1000 = pd.concat([X_sample, X_sample.iloc[: 1000 - n_rows]], axis=0)
    t_batch_start = time.perf_counter()
    _ = engine.predict(X_1000)
    batch_sec = time.perf_counter() - t_batch_start

    return {
        "single_bond_p50_ms": float(np.percentile(latencies_ms, 50)),
        "single_bond_p95_ms": float(np.percentile(latencies_ms, 95)),
        "single_bond_p99_ms": float(np.percentile(latencies_ms, 99)),
        "batch_1000_sec": float(batch_sec),
        "batch_throughput_bonds_per_sec": float(1000.0 / max(batch_sec, 1e-9)),
    }


def _print_summary_table(benchmarks: dict[str, Any]) -> None:
    """Print a clean formatted summary table to stdout."""
    header = (
        f"{'Regime / Method':<28} | {'MAE':>7} | {'RMSE':>7} | "
        f"{'Cov80':>7} | {'Cov90':>7} | {'Cov95':>7} | {'Width90':>8} | {'Winkler90':>9}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print("YUBI ILLIQUID BOND VALUATION & UNCERTAINTY CALIBRATION BENCHMARKS")
    print(sep)
    print(header)
    print(sep)

    rows = [
        ("Test Normal (Static CQR)", benchmarks["test_normal"]),
        ("Test Shock (Static CQR)", benchmarks["test_shock_static"]),
        ("Test Shock (Adaptive ACI)", benchmarks["test_shock_aci"]),
    ]
    for label, m in rows:
        print(
            f"{label:<28} | {m['MAE']:7.4f} | {m['RMSE']:7.4f} | "
            f"{m['empirical_coverage_80']*100:6.2f}% | {m['empirical_coverage_90']*100:6.2f}% | "
            f"{m['empirical_coverage_95']*100:6.2f}% | {m['mean_interval_width_90']:8.4f} | "
            f"{m['winkler_score_90']:9.4f}"
        )
    print(sep)
    lat = benchmarks["latency"]
    print(
        f"Train+Calibrate: {lat['train_calibrate_sec']:.3f}s | "
        f"Single-Bond Latency (p50/p95/p99): "
        f"{lat['single_bond_p50_ms']:.2f} / {lat['single_bond_p95_ms']:.2f} / {lat['single_bond_p99_ms']:.2f} ms | "
        f"Batch 1k: {lat['batch_1000_sec']:.4f}s ({lat['batch_throughput_bonds_per_sec']:.0f} bonds/s)"
    )
    print(sep + "\n")


def run_pipeline(output_dir: Path | str = Path("outputs")) -> dict[str, Any]:
    """Execute the full simulation, training, calibration, evaluation, and reporting pipeline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sim = IlliquidBondMarketSimulator(SimulationConfig(random_seed=42))
    splits = sim.generate_splits(n_samples=6000)

    train_df = splits["train"]
    cal_df = splits["calibration"]
    test_normal_df = splits["test_normal"]
    test_shock_df = splits["test_shock"]

    target = "clean_price"
    X_train, y_train = train_df.drop(columns=[target]), train_df[target]
    X_cal, y_cal = cal_df.drop(columns=[target]), cal_df[target]
    X_normal, y_normal = test_normal_df.drop(columns=[target]), test_normal_df[target]
    X_shock, y_shock = test_shock_df.drop(columns=[target]), test_shock_df[target]

    engine = CQRValuationEngine(ModelConfig(random_seed=42))
    t0 = time.perf_counter()
    engine.fit(X_train, y_train)
    engine.calibrate(X_cal, y_cal)
    train_calibrate_sec = time.perf_counter() - t0

    preds_normal = engine.predict(X_normal)
    normal_metrics = engine.metrics(y_normal, preds_normal)

    preds_shock_static = engine.predict(X_shock)
    shock_static_metrics = engine.metrics(y_shock, preds_shock_static)

    shock_aci_metrics, preds_shock_aci = _evaluate_aci_shock(
        engine, X_shock, y_shock, shock_static_metrics
    )

    latency_metrics = _benchmark_latency(engine, X_normal)
    latency_metrics["train_calibrate_sec"] = float(train_calibrate_sec)

    benchmarks: dict[str, Any] = {
        "dataset_sizes": {
            "train": len(train_df),
            "calibration": len(cal_df),
            "test_normal": len(test_normal_df),
            "test_shock": len(test_shock_df),
        },
        "test_normal": normal_metrics,
        "test_shock_static": shock_static_metrics,
        "test_shock_aci": shock_aci_metrics,
        "latency": latency_metrics,
    }

    benchmarks_path = out_dir / "benchmarks.json"
    benchmarks_path.write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")

    report_path = generate_audit_report(
        benchmarks=benchmarks,
        test_normal_df=test_normal_df,
        preds_normal=preds_normal,
        y_shock=y_shock,
        preds_shock_static=preds_shock_static,
        preds_shock_aci=preds_shock_aci,
        output_path=out_dir / "audit_report.html",
    )

    _print_summary_table(benchmarks)
    print(f"Saved benchmarks to: {benchmarks_path}")
    print(f"Saved HTML audit report to: {report_path}")
    return benchmarks


if __name__ == "__main__":
    run_pipeline()
