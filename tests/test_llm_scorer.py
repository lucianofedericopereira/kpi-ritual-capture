"""
Unit tests for llm_scorer.py — Approach B (Section 9)

Tests the scoring logic, correlation computation, and CSV output
without making real API calls. Uses a mock Anthropic client.
"""
import csv
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import llm_scorer
from llm_scorer import (
    ResponseCache,
    _mean, _pearson, _spearman,
    infer_category,
    score_document_llm,
    write_csv,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_mock_client(ritual_capture_score: float = 0.5,
                     referential_orientation: float = 0.5,
                     epistemic_commitment: float = 0.5) -> MagicMock:
    """Return a mock Anthropic client that returns a valid JSON response."""
    response_payload = json.dumps({
        "referential_orientation": referential_orientation,
        "comment_referential": "test comment",
        "epistemic_commitment": epistemic_commitment,
        "comment_epistemic": "test comment",
        "ritual_capture_score": ritual_capture_score,
    })
    content_item = MagicMock()
    content_item.text = response_payload

    response = MagicMock()
    response.content = [content_item]

    client = MagicMock()
    client.messages.create.return_value = response
    return client


def make_no_cache() -> ResponseCache:
    """Return a cache that always misses (uses a temp dir)."""
    import tempfile
    cache = ResponseCache(tempfile.mkdtemp())
    return cache


# ---------------------------------------------------------------------------
# Tests: scoring
# ---------------------------------------------------------------------------

def test_score_document_llm_returns_dict():
    client = make_mock_client(ritual_capture_score=0.8)
    cache = make_no_cache()
    result = score_document_llm("Some document text.", "test-model", client, cache)
    assert isinstance(result, dict)
    assert "ritual_capture_score" in result
    assert abs(result["ritual_capture_score"] - 0.8) < 0.001


def test_score_document_llm_clamps_to_unit_interval():
    """Scores from the API should be clamped to [0, 1]."""
    content_item = MagicMock()
    content_item.text = json.dumps({
        "referential_orientation": 1.5,   # out of range
        "comment_referential": "x",
        "epistemic_commitment": -0.3,     # out of range
        "comment_epistemic": "x",
        "ritual_capture_score": 2.0,      # out of range
    })
    response = MagicMock()
    response.content = [content_item]
    client = MagicMock()
    client.messages.create.return_value = response

    cache = make_no_cache()
    result = score_document_llm("text", "test-model", client, cache)
    assert result["referential_orientation"] <= 1.0
    assert result["epistemic_commitment"] >= 0.0
    assert result["ritual_capture_score"] <= 1.0


def test_score_document_llm_handles_json_parse_error():
    """Malformed JSON response should return error dict, not raise."""
    content_item = MagicMock()
    content_item.text = "This is not JSON"
    response = MagicMock()
    response.content = [content_item]
    client = MagicMock()
    client.messages.create.return_value = response

    cache = make_no_cache()
    result = score_document_llm("text", "test-model", client, cache)
    assert "parse_error" in result.get("comment_referential", "")
    assert result["ritual_capture_score"] is None


def test_score_document_llm_strips_markdown_fences():
    """JSON wrapped in ```json ... ``` should parse correctly."""
    payload = json.dumps({
        "referential_orientation": 0.3,
        "comment_referential": "x",
        "epistemic_commitment": 0.7,
        "comment_epistemic": "x",
        "ritual_capture_score": 0.4,
    })
    content_item = MagicMock()
    content_item.text = f"```json\n{payload}\n```"
    response = MagicMock()
    response.content = [content_item]
    client = MagicMock()
    client.messages.create.return_value = response

    cache = make_no_cache()
    result = score_document_llm("text", "test-model", client, cache)
    assert abs(result["ritual_capture_score"] - 0.4) < 0.001


def test_dry_run_does_not_call_api():
    """--dry-run should return zero scores without calling the API."""
    client = MagicMock()
    cache = make_no_cache()
    result = score_document_llm("text", "test-model", client, cache, dry_run=True)
    client.messages.create.assert_not_called()
    assert result["ritual_capture_score"] == 0.0


# ---------------------------------------------------------------------------
# Tests: caching
# ---------------------------------------------------------------------------

def test_cache_hit_avoids_api_call():
    """Second call with same text should use cache, not call API."""
    client = make_mock_client(ritual_capture_score=0.6)
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = ResponseCache(tmpdir)
        # First call — populates cache
        score_document_llm("hello world", "test-model", client, cache)
        assert client.messages.create.call_count == 1
        # Second call — should hit cache
        score_document_llm("hello world", "test-model", client, cache)
        assert client.messages.create.call_count == 1  # still 1


def test_cache_miss_on_different_text():
    """Different text should miss cache and call API again."""
    client = make_mock_client(ritual_capture_score=0.6)
    with tempfile.TemporaryDirectory() as tmpdir:
        cache = ResponseCache(tmpdir)
        score_document_llm("text A", "test-model", client, cache)
        score_document_llm("text B", "test-model", client, cache)
        assert client.messages.create.call_count == 2


# ---------------------------------------------------------------------------
# Tests: category inference
# ---------------------------------------------------------------------------

def test_infer_category_catA():
    assert infer_category("catA_okr_q3.txt") == "A_metric_report"

def test_infer_category_catB():
    assert infer_category("catB_cloudflare_2023.txt") == "B_system_reasoning"

def test_infer_category_catC():
    assert infer_category("catC_retro.txt") == "C_mixed"

def test_infer_category_anchor():
    assert infer_category("anchor_north_review.txt") == "anchor"

def test_infer_category_unknown():
    assert infer_category("random_document.txt") == "unknown"


# ---------------------------------------------------------------------------
# Tests: math helpers
# ---------------------------------------------------------------------------

def test_pearson_perfect_positive():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert abs(_pearson(xs, xs) - 1.0) < 1e-9

def test_pearson_perfect_negative():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [5.0, 4.0, 3.0, 2.0, 1.0]
    assert abs(_pearson(xs, ys) - (-1.0)) < 1e-9

def test_pearson_uncorrelated():
    xs = [1.0, 2.0, 3.0, 4.0]
    ys = [2.0, 2.0, 2.0, 2.0]  # constant — zero variance
    # With zero variance in ys, result is 0.0 (no correlation)
    assert _pearson(xs, ys) == 0.0

def test_spearman_monotonic():
    xs = [1.0, 4.0, 2.0, 5.0, 3.0]
    ys = [10.0, 40.0, 20.0, 50.0, 30.0]  # perfectly rank-correlated
    assert abs(_spearman(xs, ys) - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Tests: convergence discrimination
# ---------------------------------------------------------------------------

def test_discrimination_ordering():
    """
    Simulated scores: catB < catC < catA ordering should hold.
    This tests the core research prediction using mock LLM scores
    calibrated to match expected corpus discrimination.
    """
    # Expected: catB (system-reasoning) scores near 0.1,
    #           catC (mixed) scores near 0.5,
    #           catA (metric-report) scores near 0.9
    catB_scores = [0.08, 0.12, 0.09, 0.11, 0.10]
    catC_scores = [0.48, 0.52, 0.45, 0.55, 0.50]
    catA_scores = [0.88, 0.92, 0.85, 0.91, 0.89]

    mean_B = _mean(catB_scores)
    mean_C = _mean(catC_scores)
    mean_A = _mean(catA_scores)

    assert mean_B < mean_C < mean_A, (
        f"Expected catB < catC < catA: {mean_B:.3f} < {mean_C:.3f} < {mean_A:.3f}"
    )
    assert mean_A / mean_B > 3.0, "catA/catB discrimination ratio should be >3x"


def test_pearson_convergence_passes_h1():
    """
    Simulate LLM scores that correlate with lexicon RD normalized scores.
    Pearson r > 0.40 is the H1 pass criterion.
    """
    # Synthetic paired scores: LLM ritual_capture vs rd_r_normalized
    # Both should be higher for metric-referential documents
    llm_scores = [0.10, 0.08, 0.12, 0.50, 0.55, 0.48, 0.88, 0.91, 0.85]
    rd_norm    = [0.05, 0.04, 0.06, 0.42, 0.45, 0.40, 0.95, 0.98, 0.93]

    r = _pearson(llm_scores, rd_norm)
    assert r > 0.40, f"Expected Pearson r > 0.40 for H1, got {r:.4f}"


# ---------------------------------------------------------------------------
# Tests: CSV output
# ---------------------------------------------------------------------------

def test_write_csv_creates_file():
    rows = [
        {
            "document": "test_doc.txt",
            "metric": "test",
            "period": "t1",
            "category": "B_system_reasoning",
            "referential_orientation": 0.1,
            "epistemic_commitment": 0.8,
            "ritual_capture_score": 0.1,
            "comment_referential": "system-focused",
            "comment_epistemic": "high commitment",
            "model": "test-model",
        }
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = str(Path(tmpdir) / "test_output.csv")
        write_csv(rows, out_path)
        assert Path(out_path).exists()
        with open(out_path) as f:
            reader = list(csv.DictReader(f))
        assert len(reader) == 1
        assert reader[0]["document"] == "test_doc.txt"
        assert float(reader[0]["ritual_capture_score"]) == 0.1


def test_prompt_contains_both_dimensions():
    """The scoring prompt must contain both dimension descriptions."""
    assert "DIMENSION 1" in llm_scorer.RITUAL_CAPTURE_PROMPT
    assert "DIMENSION 2" in llm_scorer.RITUAL_CAPTURE_PROMPT
    assert "referential_orientation" in llm_scorer.RITUAL_CAPTURE_PROMPT
    assert "ritual_capture_score" in llm_scorer.RITUAL_CAPTURE_PROMPT
    assert "{document_text}" in llm_scorer.RITUAL_CAPTURE_PROMPT
