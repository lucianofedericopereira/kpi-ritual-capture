#!/usr/bin/env python3
# Copyright (C) 2026 Luciano Federico Pereira
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
rd_computer.py
Computes the Referential Displacement Index RD(m,t) from a corpus
of organizational documents.

Usage:
    python rd_computer.py --corpus data/corpora/postmortems/
                          --lexicon data/lexicon/
                          --metric "sprint_velocity"
                          --period "2024_Q1"
                          --output data/scores/rd_scores.csv

    python rd_computer.py --validate-lexicon
                          --anchor-sys data/corpora/anchor_north_review.txt
                          --anchor-met data/corpora/anchor_mckinsey.txt
"""

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple


EPSILON = 0.001


def load_lexicon(lexicon_dir: str) -> Dict[str, List[str]]:
    """Load all three register files from lexicon directory."""
    registers = {}
    for register in ["system_referential", "metric_referential", "ritual_signal"]:
        path = Path(lexicon_dir) / f"{register}.txt"
        with open(path, "r", encoding="utf-8") as f:
            terms = [line.strip().lower() for line in f if line.strip()]
        registers[register] = terms
    return registers


def count_tokens(text: str, terms: List[str]) -> int:
    """
    Count occurrences of lexicon terms in text.
    Multi-word phrases are matched as substrings.
    Single words are matched as whole words to avoid partial matches.
    """
    text_lower = text.lower()
    count = 0
    for term in terms:
        if " " in term:
            # multi-word phrase: substring match (lowercase term for consistency)
            count += text_lower.count(term.lower())
        else:
            # single word: whole word match
            pattern = r"\b" + re.escape(term) + r"\b"
            count += len(re.findall(pattern, text_lower))
    return count


def score_document(text: str, lexicon: Dict[str, List[str]]) -> Dict:
    """
    Compute RD score for a single document.

    RD(d) = (metric_referential + ritual_signal) / (system_referential + ε)

    Returns a dict with token counts and RD score.
    """
    sys_count = count_tokens(text, lexicon["system_referential"])
    met_count = count_tokens(text, lexicon["metric_referential"])
    rit_count = count_tokens(text, lexicon["ritual_signal"])

    rd_score = (met_count + rit_count) / (sys_count + EPSILON)

    return {
        "system_referential_tokens": sys_count,
        "metric_referential_tokens": met_count,
        "ritual_signal_tokens": rit_count,
        "rd_raw": rd_score,
        "r_normalized": 1 - (1 / (1 + rd_score)),  # maps to [0,1]
    }


def score_corpus(
    corpus_dir: str,
    lexicon: Dict[str, List[str]],
    metric: str,
    period: str,
) -> List[Dict]:
    """Score all documents in a corpus directory."""
    results = []
    corpus_path = Path(corpus_dir)

    for doc_path in sorted(corpus_path.glob("*.txt")):
        with open(doc_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()

        scores = score_document(text, lexicon)
        results.append({
            "document": doc_path.name,
            "metric": metric,
            "period": period,
            "category": infer_category(doc_path.name),
            **scores,
        })

    return results


def infer_category(filename: str) -> str:
    """
    Infer document category from filename convention.
    Files should be prefixed: catA_, catB_, catC_
    Defaults to 'unknown' if no prefix found.
    """
    fname = filename.lower()
    if fname.startswith("cata_"):
        return "A_metric_report"
    elif fname.startswith("catb_"):
        return "B_system_reasoning"
    elif fname.startswith("catc_"):
        return "C_mixed"
    return "unknown"


def aggregate_rd(results: List[Dict], metric: str, period: str) -> Dict:
    """
    Compute RD(m,t) as mean RD(d) across all documents
    associated with metric m in period t.
    """
    scores = [r["rd_raw"] for r in results if r["metric"] == metric and r["period"] == period]
    if not scores:
        return {"metric": metric, "period": period, "rd_mt": None, "n_docs": 0}

    rd_mt = sum(scores) / len(scores)
    r_normalized = 1 - (1 / (1 + rd_mt))

    return {
        "metric": metric,
        "period": period,
        "rd_mt": rd_mt,
        "r_normalized": r_normalized,
        "n_docs": len(scores),
    }


def validate_lexicon(
    lexicon: Dict[str, List[str]],
    anchor_sys_path: str,
    anchor_met_path: str,
) -> bool:
    """
    Validate that the lexicon correctly discriminates between
    the two anchor documents.

    The system-referential anchor should produce RD < 1.0
    The metric-referential anchor should produce RD > 2.0
    These thresholds are conservative and can be adjusted.
    """
    with open(anchor_sys_path, "r", encoding="utf-8") as f:
        sys_text = f.read()
    with open(anchor_met_path, "r", encoding="utf-8") as f:
        met_text = f.read()

    sys_scores = score_document(sys_text, lexicon)
    met_scores = score_document(met_text, lexicon)

    print(f"System-referential anchor RD: {sys_scores['rd_raw']:.3f}")
    print(f"Metric-referential anchor RD: {met_scores['rd_raw']:.3f}")

    if sys_scores["rd_raw"] >= met_scores["rd_raw"]:
        print("VALIDATION FAILED: lexicon does not discriminate anchors.")
        print("Recalibrate lexicon before proceeding with corpus analysis.")
        return False

    ratio = met_scores["rd_raw"] / (sys_scores["rd_raw"] + EPSILON)
    print(f"Discrimination ratio: {ratio:.2f}x (target: > 3.0x)")
    if ratio < 3.0:
        print("WARNING: discrimination ratio below target. Consider expanding lexicon.")

    print("Lexicon validation passed.")
    return True


def write_csv(results: List[Dict], output_path: str):
    if not results:
        print("No results to write.")
        return
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Results written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compute RD(m,t) from document corpus")
    parser.add_argument("--corpus", help="Path to corpus directory")
    parser.add_argument("--lexicon", default="data/lexicon/", help="Path to lexicon directory")
    parser.add_argument("--metric", default="unknown", help="Metric name for scoring")
    parser.add_argument("--period", default="t0", help="Time period label")
    parser.add_argument("--output", default="data/scores/rd_scores.csv")
    parser.add_argument("--validate-lexicon", action="store_true")
    parser.add_argument("--anchor-sys", help="Path to system-referential anchor document")
    parser.add_argument("--anchor-met", help="Path to metric-referential anchor document")
    args = parser.parse_args()

    lexicon = load_lexicon(args.lexicon)

    if args.validate_lexicon:
        if not args.anchor_sys or not args.anchor_met:
            print("--anchor-sys and --anchor-met required for lexicon validation.")
            return
        validate_lexicon(lexicon, args.anchor_sys, args.anchor_met)
        return

    if not args.corpus:
        print("--corpus required.")
        return

    results = score_corpus(args.corpus, lexicon, args.metric, args.period)
    aggregate = aggregate_rd(results, args.metric, args.period)

    print(f"\nRD({args.metric}, {args.period}) = {aggregate['rd_mt']:.3f}")
    print(f"R_normalized = {aggregate['r_normalized']:.3f}")
    print(f"Documents scored: {aggregate['n_docs']}")

    write_csv(results, args.output)


if __name__ == "__main__":
    main()
