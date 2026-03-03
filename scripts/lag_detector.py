#!/usr/bin/env python3
# Copyright (C) 2026 Luciano Federico Pereira
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
lag_detector.py
Test T2: Detection lag between metric signal and practitioner awareness.

Extracts timestamps from two sources for each incident:
  - Official metric report (when the metric flagged the problem)
  - Informal practitioner signal (Slack message, commit message, postmortem draft)

Computes Δt = metric_detection_time - practitioner_detection_time
Positive Δt = practitioners knew first (ritual capture signal)
Negative Δt = metric led (diagnostic signal)

Input CSV format:
  incident_id, metric, metric_ts, practitioner_ts, source

Usage:
    python lag_detector.py --incidents data/incidents.csv
                           --output results/lag_analysis.csv
"""

import argparse
import csv
from datetime import datetime
from statistics import mean, stdev
from typing import List, Dict


TIMESTAMP_FORMATS = [
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
    "%d/%m/%Y",
]


def parse_timestamp(ts_str: str) -> datetime:
    for fmt in TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(ts_str.strip(), fmt)
        except ValueError:
            continue
    raise ValueError(f"Cannot parse timestamp: {ts_str}")


def compute_lag(metric_ts: str, practitioner_ts: str) -> float:
    """
    Returns lag in hours.
    Positive = metric was later than practitioner (practitioners knew first).
    Negative = metric was earlier (metric led detection).
    """
    m_dt = parse_timestamp(metric_ts)
    p_dt = parse_timestamp(practitioner_ts)
    delta = m_dt - p_dt
    return delta.total_seconds() / 3600


def analyze_lags(incidents: List[Dict]) -> Dict:
    lags_by_metric = {}

    for inc in incidents:
        metric = inc["metric"]
        try:
            lag = compute_lag(inc["metric_ts"], inc["practitioner_ts"])
        except (ValueError, KeyError):
            continue

        if metric not in lags_by_metric:
            lags_by_metric[metric] = []
        lags_by_metric[metric].append({
            "incident_id": inc.get("incident_id", "unknown"),
            "lag_hours": round(lag, 2),
            "direction": "metric_lagged" if lag > 0 else "metric_led",
        })

    summary = {}
    for metric, lags in lags_by_metric.items():
        lag_values = [l["lag_hours"] for l in lags]
        pct_metric_lagged = sum(1 for l in lag_values if l > 0) / len(lag_values)

        summary[metric] = {
            "metric": metric,
            "n_incidents": len(lag_values),
            "mean_lag_hours": round(mean(lag_values), 2),
            "stdev_lag_hours": round(stdev(lag_values), 2) if len(lag_values) > 1 else 0.0,
            "pct_metric_lagged": round(pct_metric_lagged, 3),
            "r2_estimate": round(pct_metric_lagged, 3),  # R2 proxy: fraction of time metric trails
            "h2_supported": pct_metric_lagged > 0.60,
        }

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--incidents", required=True)
    parser.add_argument("--output", default="results/lag_analysis.csv")
    args = parser.parse_args()

    with open(args.incidents, "r", encoding="utf-8") as f:
        incidents = list(csv.DictReader(f))

    summary = analyze_lags(incidents)

    print("\nLag Analysis Results:")
    print("─" * 60)
    for metric, s in summary.items():
        print(f"\nMetric: {metric}")
        print(f"  N incidents:         {s['n_incidents']}")
        print(f"  Mean lag (hours):    {s['mean_lag_hours']:+.1f}  "
              f"({'metric trails' if s['mean_lag_hours'] > 0 else 'metric leads'})")
        print(f"  % metric lagged:     {s['pct_metric_lagged']*100:.0f}%")
        print(f"  R2 proxy:            {s['r2_estimate']:.3f}")
        print(f"  H2 supported:        {'YES' if s['h2_supported'] else 'NO'}")

    rows = list(summary.values())
    if rows:
        from pathlib import Path
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
