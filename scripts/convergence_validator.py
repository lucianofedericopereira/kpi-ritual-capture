#!/usr/bin/env python3
# Copyright (C) 2026 Luciano Federico Pereira
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
convergence_validator.py
Tests H1: convergent validity between V(m,O,t) and RD(m,t).

Merges V scores and RD scores for matched metrics and periods,
computes Pearson r and Spearman rho, runs Mann-Whitney U for H3,
and outputs a summary report.

Usage:
    python convergence_validator.py
           --v-scores data/scores/v_scores.csv
           --rd-scores data/scores/rd_scores.csv
           --output results/convergence_report.csv
"""

import argparse
import csv
import math
from collections import defaultdict
from typing import Dict, List, Tuple


def load_csv(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pearson_r(x: List[float], y: List[float]) -> float:
    """Compute Pearson correlation coefficient."""
    n = len(x)
    if n < 3:
        return float("nan")
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    den_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
    den_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))
    if den_x == 0 or den_y == 0:
        return float("nan")
    return num / (den_x * den_y)


def rank(data: List[float]) -> List[float]:
    """Compute ranks for Spearman correlation."""
    sorted_data = sorted(enumerate(data), key=lambda x: x[1])
    ranks = [0.0] * len(data)
    for rank_val, (idx, _) in enumerate(sorted_data, 1):
        ranks[idx] = float(rank_val)
    return ranks


def spearman_rho(x: List[float], y: List[float]) -> float:
    """Compute Spearman rank correlation."""
    return pearson_r(rank(x), rank(y))


def mann_whitney_u(group1: List[float], group2: List[float]) -> Tuple[float, str]:
    """
    Compute Mann-Whitney U statistic.
    Returns U and a qualitative interpretation.
    Note: for proper p-values use scipy in production.
    """
    n1, n2 = len(group1), len(group2)
    if n1 == 0 or n2 == 0:
        return float("nan"), "insufficient data"

    u1 = sum(1 for a in group1 for b in group2 if a > b) + \
         sum(0.5 for a in group1 for b in group2 if a == b)
    u2 = n1 * n2 - u1
    u = min(u1, u2)

    # Approximate interpretation based on U / (n1*n2)
    effect = u / (n1 * n2)
    if effect < 0.2:
        interpretation = "large effect (H3 strongly supported)"
    elif effect < 0.4:
        interpretation = "medium effect (H3 supported)"
    elif effect < 0.5:
        interpretation = "small effect (H3 weakly supported)"
    else:
        interpretation = "no effect (H3 not supported)"

    return u, interpretation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v-scores", default="data/scores/v_scores.csv")
    parser.add_argument("--rd-scores", default="data/scores/rd_scores.csv")
    parser.add_argument("--output", default="results/convergence_report.csv")
    args = parser.parse_args()

    v_data = load_csv(args.v_scores)
    rd_data = load_csv(args.rd_scores)

    # Build lookup: (metric, period) -> aggregated RD r_normalized
    rd_lookup = defaultdict(list)
    for row in rd_data:
        key = (row["metric"], row["period"])
        rd_lookup[key].append(float(row["r_normalized"]))

    rd_aggregated = {
        k: sum(v) / len(v)
        for k, v in rd_lookup.items()
    }

    # Match V scores with RD scores
    matched_R = []
    matched_R_rd = []
    ritual_rd = []
    valid_rd = []
    results = []

    for row in v_data:
        key = (row["metric"], row["period"])
        if key not in rd_aggregated:
            continue

        R_v = float(row["R"])
        R_rd = rd_aggregated[key]
        quadrant = row["quadrant"]

        matched_R.append(R_v)
        matched_R_rd.append(R_rd)

        if quadrant == "RITUAL":
            ritual_rd.append(R_rd)
        elif quadrant == "VALID":
            valid_rd.append(R_rd)

        results.append({
            "metric": row["metric"],
            "period": row["period"],
            "R_from_V": round(R_v, 3),
            "R_from_RD": round(R_rd, 3),
            "quadrant": quadrant,
            "V": row["V"],
        })

    # Compute statistics
    r = pearson_r(matched_R, matched_R_rd)
    rho = spearman_rho(matched_R, matched_R_rd)
    u, u_interp = mann_whitney_u(ritual_rd, valid_rd)

    print("\n" + "="*60)
    print("CONVERGENCE VALIDATION REPORT")
    print("="*60)
    print(f"\nH1 — Convergent Validity")
    print(f"  Pearson r(R_V, R_RD):    {r:.3f}")
    print(f"  Spearman rho:            {rho:.3f}")
    print(f"  N matched pairs:         {len(matched_R)}")
    if r > 0.40:
        print(f"  -> H1 SUPPORTED (r > 0.40)")
    elif r > 0.20:
        print(f"  -> H1 WEAKLY SUPPORTED (r > 0.20)")
    else:
        print(f"  -> H1 NOT SUPPORTED")

    print(f"\nH3 — Quadrant Prediction")
    print(f"  RITUAL group mean RD:    {sum(ritual_rd)/len(ritual_rd):.3f}" if ritual_rd else "  No RITUAL metrics in sample")
    print(f"  VALID group mean RD:     {sum(valid_rd)/len(valid_rd):.3f}" if valid_rd else "  No VALID metrics in sample")
    print(f"  Mann-Whitney U:          {u}")
    print(f"  Interpretation:          {u_interp}")

    print(f"\nMatched pairs:")
    for r_row in results:
        print(f"  {r_row['metric']:30s} [{r_row['period']}]  "
              f"R_V={r_row['R_from_V']:.3f}  R_RD={r_row['R_from_RD']:.3f}  "
              f"Q={r_row['quadrant']}")

    # Write output
    if results:
        from pathlib import Path
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
