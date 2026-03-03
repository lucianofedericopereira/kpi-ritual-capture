#!/usr/bin/env python3
# Copyright (C) 2026 Luciano Federico Pereira
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
llm_scorer.py — Approach B: LLM-based ritual capture detection
Section 9 of paper2_empirical_validation.md

Scores documents for ritual capture using a language model at the pragmatic
level — what the author is *doing* with language — rather than the
lexicographic level used by rd_computer.py.

The LLM detects register orientation and epistemic commitment, producing a
ritual_capture_score (0.0–1.0) that can be compared against:
  - rd_r_normalized from rd_computer.py (lexicographic approach, Approach A)
  - R(m,t) from v_scorer.py (structured scoring model)

Triple convergence across all three instruments constitutes strong evidence
for the construct's validity (see Section 9, paper2).

Usage:
    # Score a corpus directory
    python3 llm_scorer.py --corpus data/corpora/postmortems/ \\
                          --output results/llm_scores.csv

    # Score across all subdirectories
    python3 llm_scorer.py --corpus data/corpora/ \\
                          --output results/llm_scores.csv

    # Score and compare against existing RD scores
    python3 llm_scorer.py --corpus data/corpora/ \\
                          --output results/llm_scores.csv \\
                          --compare results/rd_scores.csv

    # Score a single file
    python3 llm_scorer.py --file data/corpora/mixed_public/anchor_north_review.txt

    # Preview prompt without API call
    python3 llm_scorer.py --file data/corpora/mixed_public/anchor_north_review.txt --dry-run

    # Use Ollama (local, no API key required)
    python3 llm_scorer.py --corpus data/corpora/ --output results/llm_scores.csv \\
                          --backend ollama --ollama-model llama3.2

    # Ollama with custom server URL
    python3 llm_scorer.py --corpus data/corpora/ --backend ollama \\
                          --ollama-model mistral --ollama-url http://localhost:11434

Backends:
    anthropic (default): requires ANTHROPIC_API_KEY + pip install anthropic>=0.20.0
    ollama:              requires Ollama running locally (https://ollama.com), no API key
                         recommended models: llama3.2, mistral, qwen2.5
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Section 9.1 prompt (verbatim from paper2_empirical_validation.md)
# ---------------------------------------------------------------------------

RITUAL_CAPTURE_PROMPT = """You are analyzing organizational documents about software engineering metrics.
Classify the following document on two dimensions.

DIMENSION 1 — Referential orientation:
Does the language primarily describe the technical system the metric
is supposed to measure (SYSTEM-REFERENTIAL), or does it primarily
describe the metric's relationship to its own targets and reporting
cadence (METRIC-REFERENTIAL)?

DIMENSION 2 — Epistemic commitment:
Does the document contain evidence that the author believes the metric
accurately reflects system state (HIGH COMMITMENT), or evidence of
dissociation between metric output and system reality (LOW COMMITMENT)?

Respond ONLY with a JSON object in this exact format:
{{
  "referential_orientation": <float 0.0-1.0>,
  "comment_referential": "<one sentence>",
  "epistemic_commitment": <float 0.0-1.0>,
  "comment_epistemic": "<one sentence>",
  "ritual_capture_score": <float 0.0-1.0>
}}

Where:
  referential_orientation: 0.0 = fully system-referential, 1.0 = fully metric-referential
  epistemic_commitment: 0.0 = full dissociation, 1.0 = full commitment
  ritual_capture_score: your overall assessment combining both dimensions

Document to analyze:
---
{document_text}
---
"""

# Default models
DEFAULT_MODEL_ANTHROPIC  = "claude-haiku-4-5-20251001"
DEFAULT_MODEL_OLLAMA     = "llama3.2"
DEFAULT_MODEL_CLAUDE_CLI = "sonnet"   # alias accepted by claude -p (sonnet|haiku|opus)
DEFAULT_MODEL            = DEFAULT_MODEL_ANTHROPIC
DEFAULT_OLLAMA_URL       = "http://localhost:11434"

# Truncate documents to this many characters before sending to the API.
# Long documents yield diminishing returns; 3000 chars covers typical postmortems.
MAX_DOC_CHARS = 3000

# Seconds to sleep between API calls to avoid rate limits.
API_CALL_DELAY = 0.5


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class ResponseCache:
    """
    Disk-backed cache keyed by SHA256(document_text + model).
    Prevents redundant API calls when re-running analysis.
    """

    def __init__(self, cache_dir: str = ".llm_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)

    def _key(self, text: str, model: str) -> str:
        payload = f"{model}:{text}"
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, text: str, model: str) -> Optional[dict]:
        path = self.cache_dir / (self._key(text, model) + ".json")
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return None

    def set(self, text: str, model: str, response: dict) -> None:
        path = self.cache_dir / (self._key(text, model) + ".json")
        with open(path, "w") as f:
            json.dump(response, f, indent=2)


# ---------------------------------------------------------------------------
# Ollama client — matches the anthropic.Anthropic messages.create() interface
# so score_document_llm works unchanged for both backends.
# Uses stdlib urllib (no extra dependencies).
# ---------------------------------------------------------------------------

class _OllamaResponse:
    """Minimal wrapper so response.content[0].text works like the Anthropic SDK."""
    def __init__(self, text: str):
        self.content = [type("_Item", (), {"text": text})()]


class OllamaClient:
    """
    Thin wrapper around Ollama's /api/chat endpoint that exposes the same
    messages.create() interface as anthropic.Anthropic.

    Usage:
        client = OllamaClient(base_url="http://localhost:11434")
        response = client.messages.create(
            model="llama3.2",
            max_tokens=500,
            messages=[{"role": "user", "content": "..."}]
        )
        text = response.content[0].text

    Supported models (via `ollama pull <model>`):
        llama3.2, mistral, qwen2.5, gemma3, phi4, etc.
    See: https://ollama.com/library
    """

    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL):
        self.base_url = base_url.rstrip("/")
        self.messages = self  # messages.create() compatibility

    def create(self, model: str, max_tokens: int, messages: list) -> _OllamaResponse:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode())
                text = body["message"]["content"]
                return _OllamaResponse(text)
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Ollama request failed: {e}\n"
                f"Is Ollama running at {self.base_url}? "
                f"Start with: ollama serve"
            ) from e
        except KeyError as e:
            raise RuntimeError(f"Unexpected Ollama response format: {e}") from e

    @classmethod
    def check_available(cls, base_url: str = DEFAULT_OLLAMA_URL) -> bool:
        """Return True if Ollama is reachable at base_url."""
        try:
            with urllib.request.urlopen(base_url, timeout=3):
                return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Claude CLI client — uses `claude -p` subprocess, authenticated via Pro account.
# No ANTHROPIC_API_KEY required; uses the same OAuth session as Claude Code.
# ---------------------------------------------------------------------------

import subprocess as _subprocess


class ClaudeCodeClient:
    """
    Calls the `claude` CLI in non-interactive (--print) mode as a subprocess.
    Authenticated via the user's Claude.ai Pro account OAuth session —
    no separate API key required.

    Exposes the same messages.create() interface as anthropic.Anthropic and
    OllamaClient so score_document_llm() works unchanged.

    Recommended models (passed as --model alias):
        sonnet  →  claude-sonnet-4-6  (best quality)
        haiku   →  claude-haiku-4-5   (fastest)
        opus    →  claude-opus-4-6    (most capable)
    """

    def __init__(self, model: str = DEFAULT_MODEL_CLAUDE_CLI):
        self.default_model = model
        self.messages = self  # messages.create() compatibility

    def create(self, model: str, max_tokens: int, messages: list) -> _OllamaResponse:
        user_content = next(
            (m["content"] for m in messages if m["role"] == "user"), ""
        )
        result = _subprocess.run(
            [
                "claude", "-p", user_content,
                "--model", model,
                "--output-format", "text",
                "--no-session-persistence",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"claude CLI exited {result.returncode}: {result.stderr.strip()}"
            )
        return _OllamaResponse(result.stdout.strip())

    @classmethod
    def check_available(cls) -> bool:
        """Return True if the `claude` CLI is on PATH."""
        try:
            r = _subprocess.run(
                ["claude", "--version"], capture_output=True, timeout=5
            )
            return r.returncode == 0
        except Exception:
            return False


# ---------------------------------------------------------------------------
# LLM scoring
# ---------------------------------------------------------------------------

def score_document_llm(
    text: str,
    model: str,
    client,  # anthropic.Anthropic or OllamaClient
    cache: ResponseCache,
    dry_run: bool = False,
) -> dict:
    """
    Score a document using the LLM ritual capture prompt (Section 9.1).
    Returns parsed JSON response dict.
    """
    truncated = text[:MAX_DOC_CHARS]

    if dry_run:
        print(RITUAL_CAPTURE_PROMPT.format(document_text=truncated))
        return {
            "referential_orientation": 0.0,
            "comment_referential": "[dry-run]",
            "epistemic_commitment": 0.0,
            "comment_epistemic": "[dry-run]",
            "ritual_capture_score": 0.0,
        }

    cached = cache.get(truncated, model)
    if cached is not None:
        return cached

    response = client.messages.create(
        model=model,
        max_tokens=500,
        messages=[{
            "role": "user",
            "content": RITUAL_CAPTURE_PROMPT.format(document_text=truncated),
        }],
    )

    raw_text = response.content[0].text.strip()

    try:
        # Strip markdown code fences if the model wraps the JSON
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]

        result = json.loads(raw_text)
        # Clamp all float fields to [0, 1]
        for field in ("referential_orientation", "epistemic_commitment", "ritual_capture_score"):
            if field in result:
                result[field] = max(0.0, min(1.0, float(result[field])))
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        result = {
            "referential_orientation": None,
            "comment_referential": f"parse_error: {e}",
            "epistemic_commitment": None,
            "comment_epistemic": "",
            "ritual_capture_score": None,
            "raw_response": raw_text,
        }

    cache.set(truncated, model, result)
    return result


# ---------------------------------------------------------------------------
# Category inference (same convention as rd_computer.py)
# ---------------------------------------------------------------------------

def infer_category(filename: str) -> str:
    fname = filename.lower()
    if fname.startswith("cata_"):
        return "A_metric_report"
    if fname.startswith("catb_"):
        return "B_system_reasoning"
    if fname.startswith("catc_"):
        return "C_mixed"
    if "anchor" in fname:
        return "anchor"
    return "unknown"


# ---------------------------------------------------------------------------
# Corpus scoring
# ---------------------------------------------------------------------------

def score_corpus(
    corpus_dir: str,
    model: str,
    client,
    cache: ResponseCache,
    metric: str = "ritual_capture",
    period: str = "llm_run",
    dry_run: bool = False,
    verbose: bool = True,
) -> List[dict]:
    """Score all .txt documents in a corpus directory."""
    results = []
    corpus_path = Path(corpus_dir)
    doc_paths = sorted(corpus_path.glob("*.txt"))

    if not doc_paths:
        # If directory has subdirectories, recurse one level
        for sub in sorted(corpus_path.iterdir()):
            if sub.is_dir():
                doc_paths += sorted(sub.glob("*.txt"))

    for doc_path in doc_paths:
        with open(doc_path, encoding="utf-8", errors="replace") as f:
            text = f.read()

        if verbose:
            print(f"  Scoring: {doc_path.name} ... ", end="", flush=True)

        llm_result = score_document_llm(text, model, client, cache, dry_run=dry_run)

        row = {
            "document": doc_path.name,
            "metric": metric,
            "period": period,
            "category": infer_category(doc_path.name),
            "referential_orientation": llm_result.get("referential_orientation"),
            "epistemic_commitment": llm_result.get("epistemic_commitment"),
            "ritual_capture_score": llm_result.get("ritual_capture_score"),
            "comment_referential": llm_result.get("comment_referential", ""),
            "comment_epistemic": llm_result.get("comment_epistemic", ""),
            "model": model,
        }
        results.append(row)

        if verbose:
            rc = llm_result.get("ritual_capture_score")
            print(f"ritual_capture={rc:.3f}" if rc is not None else "error")

        if not dry_run:
            time.sleep(API_CALL_DELAY)

    return results


def write_csv(results: List[dict], output_path: str) -> None:
    if not results:
        print("No results to write.")
        return
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "document", "metric", "period", "category",
        "referential_orientation", "epistemic_commitment", "ritual_capture_score",
        "comment_referential", "comment_epistemic", "model",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"Results written to {output_path}")


# ---------------------------------------------------------------------------
# Convergence comparison
# ---------------------------------------------------------------------------

def compare_with_rd(
    llm_results: List[dict],
    rd_csv_path: str,
) -> None:
    """
    Compare LLM ritual_capture_score against lexicographic rd_r_normalized.
    Computes Pearson r and Spearman rho across matched documents.
    Prints the triple-convergence report.
    """
    # Load RD scores
    rd_by_doc = {}
    with open(rd_csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rd_by_doc[row["document"]] = float(row["r_normalized"])

    # Match documents
    matched_llm = []
    matched_rd = []
    unmatched = []
    for r in llm_results:
        doc = r["document"]
        rc = r.get("ritual_capture_score")
        if rc is None:
            continue
        if doc in rd_by_doc:
            matched_llm.append(float(rc))
            matched_rd.append(rd_by_doc[doc])
        else:
            unmatched.append(doc)

    n = len(matched_llm)
    if n < 3:
        print(f"\nInsufficient matched documents for correlation (n={n}, need ≥3).")
        return

    # Pearson r (stdlib)
    pearson_r = _pearson(matched_llm, matched_rd)
    spearman_rho = _spearman(matched_llm, matched_rd)

    # Category discrimination
    cat_scores = {"A": [], "B": [], "C": []}
    for r in llm_results:
        cat = r.get("category", "")
        rc = r.get("ritual_capture_score")
        if rc is None:
            continue
        if "A" in cat:
            cat_scores["A"].append(float(rc))
        elif "B" in cat:
            cat_scores["B"].append(float(rc))
        elif "C" in cat:
            cat_scores["C"].append(float(rc))

    mean_A = _mean(cat_scores["A"]) if cat_scores["A"] else None
    mean_B = _mean(cat_scores["B"]) if cat_scores["B"] else None
    mean_C = _mean(cat_scores["C"]) if cat_scores["C"] else None

    print("\n" + "=" * 60)
    print("TRIPLE CONVERGENCE REPORT")
    print("=" * 60)
    print(f"Matched documents (LLM vs RD): {n}")
    print(f"Unmatched documents: {len(unmatched)}")
    print()
    print(f"Pearson r  (LLM vs lexicon):  {pearson_r:.4f}")
    print(f"Spearman ρ (LLM vs lexicon):  {spearman_rho:.4f}")
    print()
    print("H1 convergent validity (r > 0.40): ", end="")
    print("PASS" if pearson_r > 0.40 else "FAIL", f"(r={pearson_r:.4f})")
    print()
    print("LLM ritual_capture_score by category:")
    if mean_B is not None:
        print(f"  catB (postmortems):    {mean_B:.4f}  (expected: low)")
    if mean_C is not None:
        print(f"  catC (retrospectives): {mean_C:.4f}  (expected: mid)")
    if mean_A is not None:
        print(f"  catA (OKR/QBR):        {mean_A:.4f}  (expected: high)")
    if mean_A is not None and mean_B is not None:
        print(f"  catA/catB ratio:       {mean_A/mean_B:.1f}x  (target: >3x)", end="")
        print(" PASS" if mean_A / mean_B > 3.0 else " FAIL")
    if mean_B is not None and mean_C is not None and mean_A is not None:
        ordering = mean_B < mean_C < mean_A
        print(f"  H2 ordering B<C<A:     {'PASS' if ordering else 'FAIL'}")
    print()
    print("Per-document comparison (LLM vs lexicon):")
    print(f"  {'Document':<45} {'LLM':>6} {'RD_norm':>8}")
    print("  " + "-" * 62)
    for r in llm_results:
        doc = r["document"]
        rc = r.get("ritual_capture_score")
        if rc is None or doc not in rd_by_doc:
            continue
        rd_n = rd_by_doc[doc]
        flag = "←" if abs(float(rc) - rd_n) > 0.25 else ""
        print(f"  {doc[:44]:<44} {float(rc):>6.3f} {rd_n:>8.3f}  {flag}")
    print()
    print("Note: '←' flags documents where LLM and lexicon diverge >0.25.")
    print("Divergences may indicate genuine pragmatic vs. surface-frequency differences.")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Math helpers (stdlib only — no scipy dependency for this script)
# ---------------------------------------------------------------------------

def _mean(xs):
    return sum(xs) / len(xs)

def _pearson(xs, ys):
    n = len(xs)
    mx, my = _mean(xs), _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denom = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return num / denom if denom > 0 else 0.0

def _spearman(xs, ys):
    def ranks(lst):
        sorted_idx = sorted(range(len(lst)), key=lambda i: lst[i])
        r = [0.0] * len(lst)
        for rank, idx in enumerate(sorted_idx):
            r[idx] = rank + 1
        return r
    return _pearson(ranks(xs), ranks(ys))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LLM-based ritual capture scorer (Approach B, Section 9)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--corpus", help="Path to corpus directory (processes all .txt files)")
    p.add_argument("--file", help="Path to a single document to score")
    p.add_argument("--output", default="results/llm_scores.csv", help="Output CSV path")
    p.add_argument("--compare", metavar="RD_CSV",
                   help="Path to rd_computer.py output CSV; run convergence comparison")
    p.add_argument("--metric", default="ritual_capture",
                   help="Metric label for output CSV (default: ritual_capture)")
    p.add_argument("--period", default="llm_run",
                   help="Period label for output CSV (default: llm_run)")
    p.add_argument("--backend", choices=["anthropic", "ollama", "claude-code"],
                   default="anthropic",
                   help="LLM backend: 'anthropic' (API key), 'ollama' (local), "
                        "'claude-code' (Pro account via claude CLI, no API key)")
    p.add_argument("--model", default=None,
                   help=f"Model name/alias (default: {DEFAULT_MODEL_ANTHROPIC} for Anthropic, "
                        f"{DEFAULT_MODEL_OLLAMA} for Ollama, "
                        f"{DEFAULT_MODEL_CLAUDE_CLI} for claude-code)")
    p.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL,
                   help=f"Ollama server URL (default: {DEFAULT_OLLAMA_URL})")
    p.add_argument("--cache-dir", default=".llm_cache",
                   help="Directory for response cache (default: .llm_cache)")
    p.add_argument("--no-cache", action="store_true",
                   help="Disable response caching (re-score all documents)")
    p.add_argument("--dry-run", action="store_true",
                   help="Print prompt without making API calls")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress per-document progress output")
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not args.corpus and not args.file:
        parser.print_help()
        sys.exit(1)

    # Resolve model default based on backend
    if args.model is None:
        if args.backend == "ollama":
            model = DEFAULT_MODEL_OLLAMA
        elif args.backend == "claude-code":
            model = DEFAULT_MODEL_CLAUDE_CLI
        else:
            model = DEFAULT_MODEL_ANTHROPIC
    else:
        model = args.model

    # Initialise API client (unless dry-run)
    client = None
    if not args.dry_run:
        if args.backend == "ollama":
            if not OllamaClient.check_available(args.ollama_url):
                print(f"Error: Ollama not reachable at {args.ollama_url}")
                print("  Start Ollama with: ollama serve")
                print(f"  Then pull a model: ollama pull {model}")
                sys.exit(1)
            client = OllamaClient(base_url=args.ollama_url)
            print(f"Backend: Ollama at {args.ollama_url} — model: {model}")

        elif args.backend == "claude-code":
            if not ClaudeCodeClient.check_available():
                print("Error: 'claude' CLI not found on PATH.")
                print("  Install Claude Code: https://claude.ai/code")
                sys.exit(1)
            client = ClaudeCodeClient(model=model)
            print(f"Backend: claude CLI (Pro account) — model: {model}")

        else:
            try:
                import anthropic
            except ImportError:
                print("Error: anthropic package not installed.")
                print("  pip install anthropic>=0.20.0")
                sys.exit(1)

            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                print("Error: ANTHROPIC_API_KEY environment variable not set.")
                print("  Alternatives: --backend ollama  or  --backend claude-code")
                sys.exit(1)

            client = anthropic.Anthropic(api_key=api_key)
            print(f"Backend: Anthropic API — model: {model}")

    cache = ResponseCache(args.cache_dir) if not args.no_cache else ResponseCache("/tmp/.llm_cache_nocache")

    # Score
    results = []

    if args.file:
        doc_path = Path(args.file)
        if not doc_path.exists():
            print(f"Error: file not found: {args.file}")
            sys.exit(1)
        with open(doc_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        print(f"Scoring: {doc_path.name}")
        llm_result = score_document_llm(text, model, client, cache, dry_run=args.dry_run)
        print(json.dumps(llm_result, indent=2))
        results.append({
            "document": doc_path.name,
            "metric": args.metric,
            "period": args.period,
            "category": infer_category(doc_path.name),
            **{k: llm_result.get(k) for k in (
                "referential_orientation", "epistemic_commitment", "ritual_capture_score",
                "comment_referential", "comment_epistemic"
            )},
            "model": model,
        })

    elif args.corpus:
        print(f"Scoring corpus: {args.corpus}")
        if not args.dry_run:
            print("(Cached responses reused; first run may take a minute)")
        print()
        results = score_corpus(
            args.corpus, model, client, cache,
            metric=args.metric, period=args.period,
            dry_run=args.dry_run, verbose=not args.quiet,
        )

    if results and not args.dry_run:
        write_csv(results, args.output)

    if args.compare and results:
        compare_with_rd(results, args.compare)


if __name__ == "__main__":
    main()
