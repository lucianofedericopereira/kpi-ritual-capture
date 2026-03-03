#!/usr/bin/env python3
# Copyright (C) 2026 Luciano Federico Pereira
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
trajectory_tracker.py
Test T5: Longitudinal drift vectors in C×R quadrant space.

Loads V scores from multiple time periods per metric,
computes drift vectors, and tests whether metrics under
high incentive pressure follow the predicted C-first,
R-lagging degradation sequence.

Usage:
    python trajectory_tracker.py
           --v-scores data/scores/v_scores.csv
           --output results/trajectory_report.csv
           --plot  (requires matplotlib)
"""

import argparse
import csv
from collections import defaultdict
from typing import Dict, List


def load_v_scores(path: str) -> Dict[str, List[dict]]:
    """Load V scores grouped by metric."""
    by_metric = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_metric[row["metric"]].append({
                "period": row["period"],
                "C": float(row["C"]),
                "R": float(row["R"]),
                "V": float(row["V"]),
                "P": float(row.get("P", 0.5)),
                "quadrant": row["quadrant"],
            })
    # Sort each metric's scores by period
    for metric in by_metric:
        by_metric[metric].sort(key=lambda x: x["period"])
    return dict(by_metric)


def classify_trajectory(scores: List[dict]) -> dict:
    """
    Classify the degradation trajectory for a metric.

    Predicted pattern for high-P metrics:
      1. C declines first (gaming substitution accumulates)
      2. R increases as lagging consequence (ritual capture follows)

    This is the H5 prediction.
    """
    if len(scores) < 2:
        return {"pattern": "insufficient_data"}

    first, last = scores[0], scores[-1]

    delta_C = last["C"] - first["C"]
    delta_R = last["R"] - first["R"]
    delta_V = last["V"] - first["V"]

    # Check for predicted C-first pattern across all periods
    c_declined_before_r = False
    if len(scores) >= 3:
        mid = scores[len(scores) // 2]
        # C should decline between first and mid before R rises significantly
        c_mid_delta = mid["C"] - first["C"]
        r_mid_delta = mid["R"] - first["R"]
        c_declined_before_r = (c_mid_delta < -0.05) and (r_mid_delta < abs(c_mid_delta) * 0.5)

    if delta_V < -0.15 and delta_C < -0.10 and delta_R > 0.10:
        if c_declined_before_r:
            pattern = "PREDICTED_DEGRADATION (C-first, R-lagging confirmed)"
        else:
            pattern = "DEGRADING (C and R co-degrading, sequence unclear)"
    elif delta_V < -0.10 and delta_C >= -0.05:
        pattern = "RITUAL_CAPTURE_WITHOUT_CHANNEL_DECAY (CAPTURED quadrant)"
    elif delta_V > 0.10:
        pattern = "RECOVERING"
    elif abs(delta_V) <= 0.10:
        pattern = "STABLE"
    else:
        pattern = "DEGRADING (mixed pattern)"

    return {
        "metric": scores[0].get("metric", "unknown"),
        "n_periods": len(scores),
        "periods": [s["period"] for s in scores],
        "C_trajectory": [round(s["C"], 3) for s in scores],
        "R_trajectory": [round(s["R"], 3) for s in scores],
        "V_trajectory": [round(s["V"], 3) for s in scores],
        "quadrant_trajectory": [s["quadrant"] for s in scores],
        "delta_C": round(delta_C, 3),
        "delta_R": round(delta_R, 3),
        "delta_V": round(delta_V, 3),
        "c_declined_before_r": c_declined_before_r,
        "pattern": pattern,
        "h5_supported": "PREDICTED_DEGRADATION" in pattern,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v-scores", default="data/scores/v_scores.csv")
    parser.add_argument("--output", default="results/trajectory_report.csv")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    scores_by_metric = load_v_scores(args.v_scores)
    trajectories = []

    print("\nTrajectory Analysis:")
    print("="*60)

    for metric, scores in scores_by_metric.items():
        # Inject metric name into score dicts for reporting
        for s in scores:
            s["metric"] = metric

        traj = classify_trajectory(scores)
        trajectories.append(traj)

        print(f"\nMetric: {metric}")
        print(f"  Periods:      {' -> '.join(traj.get('periods', []))}")
        print(f"  C trajectory: {traj.get('C_trajectory', [])}")
        print(f"  R trajectory: {traj.get('R_trajectory', [])}")
        print(f"  V trajectory: {traj.get('V_trajectory', [])}")
        print(f"  dC={traj.get('delta_C', '?'):+.3f}  "
              f"dR={traj.get('delta_R', '?'):+.3f}  "
              f"dV={traj.get('delta_V', '?'):+.3f}")
        print(f"  Pattern:      {traj.get('pattern', '?')}")
        print(f"  H5 supported: {'YES' if traj.get('h5_supported') else 'NO'}")

    h5_count = sum(1 for t in trajectories if t.get("h5_supported"))
    print(f"\n{'─'*60}")
    print(f"H5 summary: {h5_count}/{len(trajectories)} metrics show predicted degradation pattern")

    if trajectories:
        flat_rows = []
        for t in trajectories:
            flat_rows.append({
                "metric": t.get("metric", ""),
                "n_periods": t.get("n_periods", 0),
                "delta_C": t.get("delta_C", ""),
                "delta_R": t.get("delta_R", ""),
                "delta_V": t.get("delta_V", ""),
                "pattern": t.get("pattern", ""),
                "h5_supported": t.get("h5_supported", False),
            })
        from pathlib import Path
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=flat_rows[0].keys())
            writer.writeheader()
            writer.writerows(flat_rows)
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
