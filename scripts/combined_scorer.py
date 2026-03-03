#!/usr/bin/env python3
# Copyright (C) 2026 Luciano Federico Pereira
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
combined_scorer.py — Combined Signal Model (Section 9.5)

Joins lexicographic RD scores and LLM scores into a 2D quadrant classification.

Quadrants (S_RD × S_LLM):
  RITUAL CONFIRMED  — both high (≥ 0.5)
  VALID CONFIRMED   — both low  (< 0.5)
  DIAGNOSTIC        — RD high, LLM low  (RD > LLM, Δ > threshold)
  REFORMER          — LLM high, RD low  (LLM > RD, Δ > threshold)

When |S_RD - S_LLM| ≤ divergence_threshold: ensemble average used, quadrant by midpoint.
When |S_RD - S_LLM| >  divergence_threshold: quadrant classification overrides numeric score,
                                               document flagged for human review.

Usage:
  python3 scripts/combined_scorer.py \\
      --rd  data/scores/rd_scores.csv \\
      --llm results/llm_scores_claude.csv \\
      --output results/combined_scores.csv

  python3 scripts/combined_scorer.py --help
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DIVERGENCE_THRESHOLD = 0.25
HIGH_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_rd(path: str) -> Dict[str, float]:
    """Return {document: r_normalized} from rd_scores.csv.

    rd_scores.csv has one row per (document, metric, period).
    We average r_normalized across all rows for each document to produce a
    single document-level RD score, which is what the LLM scorer sees.
    """
    totals: Dict[str, List[float]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            doc = row["document"]
            val = float(row["r_normalized"])
            totals.setdefault(doc, []).append(val)
    return {doc: sum(vals) / len(vals) for doc, vals in totals.items()}


def load_llm(path: str) -> Dict[str, float]:
    """Return {document: ritual_capture_score} from llm_scores_claude.csv."""
    scores: Dict[str, float] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            doc = row["document"]
            scores[doc] = float(row["ritual_capture_score"])
    return scores


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify(s_rd: float, s_llm: float, threshold: float = DIVERGENCE_THRESHOLD,
             high: float = HIGH_THRESHOLD) -> Tuple[str, bool]:
    """Return (quadrant_label, divergent_flag)."""
    delta = s_llm - s_rd  # positive = LLM higher; negative = RD higher
    divergent = abs(delta) > threshold

    if not divergent:
        mid = (s_rd + s_llm) / 2
        if mid >= high:
            return "RITUAL_CONFIRMED", False
        return "VALID_CONFIRMED", False

    # Divergent cases
    if delta > 0:
        return "REFORMER", True   # LLM > RD: critical/meta-aware register
    return "DIAGNOSTIC", True     # RD > LLM: analytical/metric-dense register


def combined_score(s_rd: float, s_llm: float) -> float:
    return round((s_rd + s_llm) / 2, 4)


# ---------------------------------------------------------------------------
# Join and report
# ---------------------------------------------------------------------------

def join(rd_scores: Dict[str, float], llm_scores: Dict[str, float]
         ) -> List[Dict]:
    rows = []
    all_docs = sorted(set(rd_scores) | set(llm_scores))
    for doc in all_docs:
        s_rd = rd_scores.get(doc)
        s_llm = llm_scores.get(doc)
        if s_rd is None or s_llm is None:
            continue
        quadrant, divergent = classify(s_rd, s_llm)
        rows.append({
            "document": doc,
            "s_rd": round(s_rd, 4),
            "s_llm": round(s_llm, 4),
            "delta": round(s_llm - s_rd, 4),
            "s_combined": combined_score(s_rd, s_llm),
            "quadrant": quadrant,
            "divergent": divergent,
        })
    return rows


def write_csv(rows: List[Dict], output: str) -> None:
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fields = ["document", "s_rd", "s_llm", "delta", "s_combined",
              "quadrant", "divergent"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def print_report(rows: List[Dict]) -> None:
    quadrant_counts: Dict[str, int] = {}
    divergent_docs = []

    for r in rows:
        q = r["quadrant"]
        quadrant_counts[q] = quadrant_counts.get(q, 0) + 1
        if r["divergent"]:
            divergent_docs.append(r)

    print("\n" + "=" * 62)
    print("COMBINED SIGNAL MODEL REPORT")
    print("=" * 62)
    print(f"Documents matched: {len(rows)}")
    print(f"Divergence threshold: {DIVERGENCE_THRESHOLD}  |  High threshold: {HIGH_THRESHOLD}")
    print()

    order = ["RITUAL_CONFIRMED", "VALID_CONFIRMED", "DIAGNOSTIC", "REFORMER"]
    descriptions = {
        "RITUAL_CONFIRMED": "both high — intervention warranted",
        "VALID_CONFIRMED":  "both low  — metric functioning",
        "DIAGNOSTIC":       "RD > LLM  — analytical/metric-dense, review reporting sections",
        "REFORMER":         "LLM > RD  — critical/meta-aware, surfaces self-correcting agents",
    }
    print("Quadrant distribution:")
    for q in order:
        n = quadrant_counts.get(q, 0)
        desc = descriptions[q]
        print(f"  {q:<20} {n:>3}   ({desc})")

    print()
    print(f"{'Document':<52} {'RD':>6} {'LLM':>6} {'Δ':>7}  Quadrant")
    print("-" * 90)
    for r in sorted(rows, key=lambda x: x["s_combined"], reverse=True):
        flag = " ←" if r["divergent"] else ""
        print(f"  {r['document']:<50} {r['s_rd']:>6.3f} {r['s_llm']:>6.3f}"
              f" {r['delta']:>+7.3f}  {r['quadrant']}{flag}")

    if divergent_docs:
        print()
        print(f"Divergent documents ({len(divergent_docs)}) — flagged for human review:")
        for r in divergent_docs:
            print(f"  [{r['quadrant']}] {r['document']}  "
                  f"RD={r['s_rd']:.3f} LLM={r['s_llm']:.3f} Δ={r['delta']:+.3f}")
        print()
        print("  DIAGNOSTIC: lexicon over-fires on analytical/metric-dense text.")
        print("  REFORMER:   LLM over-fires on critical/meta-aware text (discusses")
        print("              capture without enacting it). Highest-value signal for")
        print("              surfacing practitioners who have already detected capture.")

    print("=" * 62)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Combined Signal Model: join RD and LLM scores into 2D quadrant classification."
    )
    p.add_argument("--rd", required=True, metavar="RD_CSV",
                   help="Path to rd_scores.csv (lexicographic scores)")
    p.add_argument("--llm", required=True, metavar="LLM_CSV",
                   help="Path to llm_scores_claude.csv (LLM scores)")
    p.add_argument("--output", default="results/combined_scores.csv",
                   help="Output CSV path (default: results/combined_scores.csv)")
    p.add_argument("--divergence-threshold", type=float, default=DIVERGENCE_THRESHOLD,
                   metavar="FLOAT",
                   help=f"Δ above which a document is flagged divergent (default: {DIVERGENCE_THRESHOLD})")
    args = p.parse_args()

    rd_path = Path(args.rd)
    llm_path = Path(args.llm)

    if not rd_path.exists():
        print(f"ERROR: RD file not found: {rd_path}", file=sys.stderr)
        sys.exit(1)
    if not llm_path.exists():
        print(f"ERROR: LLM file not found: {llm_path}", file=sys.stderr)
        sys.exit(1)

    rd_scores = load_rd(str(rd_path))
    llm_scores = load_llm(str(llm_path))

    rows = join(rd_scores, llm_scores)

    if not rows:
        print("ERROR: no documents matched between RD and LLM files.", file=sys.stderr)
        print(f"  RD documents:  {sorted(rd_scores)[:5]} ...", file=sys.stderr)
        print(f"  LLM documents: {sorted(llm_scores)[:5]} ...", file=sys.stderr)
        sys.exit(1)

    write_csv(rows, args.output)
    print_report(rows)
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
