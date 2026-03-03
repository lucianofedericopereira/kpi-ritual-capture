#!/usr/bin/env python3
# Copyright (C) 2026 Luciano Federico Pereira
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
v_scorer.py
Scores a metric through the V(m,O,t) formal model.
Produces C(m,O), R(m,t), quadrant classification, V score,
and drift vector when multiple time points are provided.

Usage:
    python v_scorer.py --metric sprint_velocity
                       --G 0.90 --L 0.30 --A 0.80 --P 0.85
                       --O 0.6
                       --R1 0.15 --R2 0.20 --R3 0.10

    python v_scorer.py --from-csv data/scores/v_scores.csv
                       --trajectory
"""

import argparse
import csv
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# Weight parameters — derived from theoretical synthesis
# G*P interaction carries highest weight (Goodhart primacy)
ALPHA = 0.55   # weight for G*P interaction term
BETA  = 0.25   # weight for L (latency)
GAMMA = 0.20   # weight for A (aggregation loss)

# Westrum typology O values
O_PATHOLOGICAL = 0.3
O_BUREAUCRATIC  = 0.6
O_GENERATIVE    = 1.0

# Quadrant thresholds
C_THRESHOLD = 0.55
R_THRESHOLD = 0.45

# V classification thresholds
V_VALID    = 0.70
V_RITUAL   = 0.40


@dataclass
class MetricScore:
    metric: str
    period: str = "t0"
    # Channel integrity inputs
    G: float = 0.0   # gaming susceptibility
    L: float = 0.0   # latency
    A: float = 0.0   # aggregation loss
    P: float = 0.0   # incentive pressure
    O: float = O_BUREAUCRATIC  # organizational context
    # Ritual capture inputs
    R1: float = 0.0  # predictability gap (inverted: 0 = practitioners predict perfectly)
    R2: float = 0.0  # detection lag (inverted: 0 = metric always trails)
    R3: float = 0.0  # documentation displacement (inverted: 0 = metric always overrides)
    # Computed fields
    P_eff: float = field(init=False, default=0.0)
    C: float = field(init=False, default=0.0)
    R: float = field(init=False, default=0.0)
    V: float = field(init=False, default=0.0)
    quadrant: str = field(init=False, default="")
    classification: str = field(init=False, default="")

    def __post_init__(self):
        self._compute()

    def _compute(self):
        # Effective incentive pressure modulated by organizational context
        # P_eff = P * (2 - O): pathological org doubles pressure,
        # generative org leaves it unchanged
        self.P_eff = self.P * (2 - self.O)
        self.P_eff = min(self.P_eff, 1.0)  # cap at 1.0

        # Channel integrity: G*P interaction + latency + aggregation loss
        decay = ALPHA * self.G * self.P_eff + BETA * self.L + GAMMA * self.A
        self.C = max(0.0, 1.0 - decay)

        # Ritual capture: mean of three sub-dimensions
        # Note: R1, R2, R3 are scored as their INVERSE
        # (0 = worst for the metric, 1 = best for the metric)
        # R(m,t) = 1 - mean(R1, R2, R3)
        self.R = 1.0 - ((self.R1 + self.R2 + self.R3) / 3.0)

        # Combined validity score
        self.V = self.C * (1.0 - self.R)

        # Quadrant classification
        c_high = self.C >= C_THRESHOLD
        r_low  = self.R <= R_THRESHOLD

        if c_high and r_low:
            self.quadrant = "VALID"
        elif c_high and not r_low:
            self.quadrant = "CAPTURED"
        elif not c_high and r_low:
            self.quadrant = "DEGRADED"
        else:
            self.quadrant = "RITUAL"

        # V classification
        if self.V >= V_VALID:
            self.classification = "VALID"
        elif self.V >= V_RITUAL:
            self.classification = "DEGRADED_OR_CAPTURED"
        else:
            self.classification = "RITUAL"

    def report(self) -> str:
        lines = [
            f"\n{'='*60}",
            f"Metric:          {self.metric} [{self.period}]",
            f"{'─'*60}",
            f"Inputs:",
            f"  G (gaming):    {self.G:.2f}",
            f"  L (latency):   {self.L:.2f}",
            f"  A (aggregation):{self.A:.2f}",
            f"  P (pressure):  {self.P:.2f}",
            f"  O (org context):{self.O:.2f} "
            f"({'pathological' if self.O <= 0.35 else 'bureaucratic' if self.O <= 0.75 else 'generative'})",
            f"{'─'*60}",
            f"Computed:",
            f"  P_eff:         {self.P_eff:.3f}",
            f"  C(m,O):        {self.C:.3f}   <- channel integrity",
            f"  R(m,t):        {self.R:.3f}   <- ritual capture",
            f"  V(m,O,t):      {self.V:.3f}",
            f"{'─'*60}",
            f"Classification:  {self.quadrant}",
            f"V class:         {self.classification}",
            f"{'='*60}",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "period": self.period,
            "G": self.G, "L": self.L, "A": self.A, "P": self.P, "O": self.O,
            "P_eff": round(self.P_eff, 3),
            "C": round(self.C, 3),
            "R": round(self.R, 3),
            "V": round(self.V, 3),
            "quadrant": self.quadrant,
            "classification": self.classification,
        }


def compute_drift(scores: List[MetricScore]) -> dict:
    """
    Compute drift vector from multiple time-point scores.
    Predicts trajectory direction in C×R space.
    """
    if len(scores) < 2:
        return {"drift": "insufficient data", "periods": len(scores)}

    sorted_scores = sorted(scores, key=lambda s: s.period)
    first, last = sorted_scores[0], sorted_scores[-1]

    delta_C = last.C - first.C
    delta_R = last.R - first.R
    delta_V = last.V - first.V

    # Characterize trajectory
    if delta_C < -0.1 and delta_R > 0.1:
        trajectory = "DEGRADING -> RITUAL (predicted pattern confirmed)"
    elif delta_C < -0.1 and delta_R <= 0.1:
        trajectory = "DEGRADING channel, ritual capture not yet initiated"
    elif delta_C >= -0.1 and delta_R > 0.1:
        trajectory = "RITUAL CAPTURE without channel degradation (CAPTURED quadrant risk)"
    elif delta_C > 0.05 and delta_R < -0.05:
        trajectory = "RECOVERING toward VALID"
    else:
        trajectory = "STABLE (no significant drift)"

    return {
        "metric": scores[0].metric,
        "periods": [s.period for s in sorted_scores],
        "delta_C": round(delta_C, 3),
        "delta_R": round(delta_R, 3),
        "delta_V": round(delta_V, 3),
        "trajectory": trajectory,
        "start_quadrant": first.quadrant,
        "end_quadrant": last.quadrant,
    }


def main():
    parser = argparse.ArgumentParser(description="Score metric through V(m,O,t)")
    parser.add_argument("--metric", default="unknown")
    parser.add_argument("--period", default="t0")
    parser.add_argument("--G", type=float, required=False)
    parser.add_argument("--L", type=float, required=False)
    parser.add_argument("--A", type=float, required=False)
    parser.add_argument("--P", type=float, required=False)
    parser.add_argument("--O", type=float, default=O_BUREAUCRATIC)
    parser.add_argument("--R1", type=float, default=0.5)
    parser.add_argument("--R2", type=float, default=0.5)
    parser.add_argument("--R3", type=float, default=0.5)
    parser.add_argument("--from-csv", help="Score all metrics from CSV file")
    parser.add_argument("--trajectory", action="store_true",
                        help="Compute drift vectors for metrics with multiple periods")
    parser.add_argument("--output", default="data/scores/v_scores.csv")
    args = parser.parse_args()

    if args.from_csv:
        results = []
        with open(args.from_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                score = MetricScore(
                    metric=row["metric"],
                    period=row.get("period", "t0"),
                    G=float(row["G"]), L=float(row["L"]),
                    A=float(row["A"]), P=float(row["P"]),
                    O=float(row.get("O", O_BUREAUCRATIC)),
                    R1=float(row.get("R1", 0.5)),
                    R2=float(row.get("R2", 0.5)),
                    R3=float(row.get("R3", 0.5)),
                )
                print(score.report())
                results.append(score)

        if args.trajectory:
            metrics = set(s.metric for s in results)
            for m in metrics:
                m_scores = [s for s in results if s.metric == m]
                if len(m_scores) > 1:
                    drift = compute_drift(m_scores)
                    print(f"\nTrajectory — {drift['metric']}:")
                    for k, v in drift.items():
                        print(f"  {k}: {v}")

        # Write CSV output
        if results and args.output:
            from pathlib import Path
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            rows = [s.to_dict() for s in results]
            with open(args.output, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"\nV scores written to {args.output}")
        return

    if args.G is None:
        print("Provide --G --L --A --P or --from-csv")
        return

    score = MetricScore(
        metric=args.metric, period=args.period,
        G=args.G, L=args.L, A=args.A, P=args.P, O=args.O,
        R1=args.R1, R2=args.R2, R3=args.R3,
    )
    print(score.report())


if __name__ == "__main__":
    main()
