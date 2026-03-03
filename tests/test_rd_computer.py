"""
Unit tests for rd_computer.py
Tests core measurement logic without requiring corpus files.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import rd_computer


LEXICON = {
    "system_referential": ["latency", "incident", "regression", "root cause", "failure mode"],
    "metric_referential": ["velocity", "on track", "benchmark", "dashboard", "score"],
    "ritual_signal": ["as per our KPIs", "metrics indicate", "the dashboard shows"],
}

EPSILON = rd_computer.EPSILON


def test_count_tokens_single_word():
    text = "The incident caused a regression in latency."
    count = rd_computer.count_tokens(text, ["latency", "incident", "regression"])
    assert count == 3


def test_count_tokens_whole_word_only():
    # "score" should not match inside "scorecard"
    text = "Check the scorecard."
    count = rd_computer.count_tokens(text, ["score"])
    assert count == 0


def test_count_tokens_multiword_phrase():
    text = "As per our KPIs the velocity is on track."
    count = rd_computer.count_tokens(text, ["as per our KPIs", "on track"])
    assert count == 2


def test_score_document_system_heavy():
    text = "The incident exposed a latency regression. Root cause: failure mode in dependency. Error rate spiked."
    scores = rd_computer.score_document(text, LEXICON)
    assert scores["system_referential_tokens"] >= 3
    assert scores["rd_raw"] < 1.0


def test_score_document_metric_heavy():
    text = "Velocity is on track. Dashboard shows benchmark met. Score is above threshold. Metrics indicate success."
    scores = rd_computer.score_document(text, LEXICON)
    assert scores["metric_referential_tokens"] + scores["ritual_signal_tokens"] >= 3
    assert scores["rd_raw"] > 0


def test_score_document_rd_formula():
    text = "incident regression latency"  # 3 system-referential
    scores = rd_computer.score_document(text, LEXICON)
    expected_rd = (0 + 0) / (3 + EPSILON)
    assert abs(scores["rd_raw"] - expected_rd) < 0.001


def test_r_normalized_bounds():
    text = "velocity on track benchmark dashboard score"
    scores = rd_computer.score_document(text, LEXICON)
    assert 0.0 <= scores["r_normalized"] <= 1.0


def test_infer_category_cata():
    assert rd_computer.infer_category("catA_sprint_review.txt") == "A_metric_report"


def test_infer_category_catb():
    assert rd_computer.infer_category("catB_postmortem.txt") == "B_system_reasoning"


def test_infer_category_catc():
    assert rd_computer.infer_category("catC_retro.txt") == "C_mixed"


def test_infer_category_unknown():
    assert rd_computer.infer_category("random_document.txt") == "unknown"


def test_aggregate_rd_empty():
    result = rd_computer.aggregate_rd([], "sprint_velocity", "t0")
    assert result["rd_mt"] is None
    assert result["n_docs"] == 0


def test_aggregate_rd_multiple_docs():
    results = [
        {"metric": "sprint_velocity", "period": "t0", "rd_raw": 2.0},
        {"metric": "sprint_velocity", "period": "t0", "rd_raw": 4.0},
    ]
    agg = rd_computer.aggregate_rd(results, "sprint_velocity", "t0")
    assert abs(agg["rd_mt"] - 3.0) < 0.001
    assert agg["n_docs"] == 2


def test_validate_lexicon_passes():
    sys_text = "The incident cascaded. Latency spiked. Root cause was a race condition. Regression in error rate."
    met_text = "Velocity on track. Benchmark met. Dashboard shows score aligned. OKR status reported. Cadence compliance."
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f_sys:
        f_sys.write(sys_text)
        sys_path = f_sys.name
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f_met:
        f_met.write(met_text)
        met_path = f_met.name
    try:
        result = rd_computer.validate_lexicon(LEXICON, sys_path, met_path)
        assert result is True
    finally:
        os.unlink(sys_path)
        os.unlink(met_path)


def test_validate_lexicon_fails_when_inverted():
    # If we swap sys and met anchors, validation should fail
    sys_text = "Velocity on track. Benchmark met. Dashboard score aligned."
    met_text = "The incident cascaded. Latency spiked. Root cause identified."
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f_sys:
        f_sys.write(sys_text)
        sys_path = f_sys.name
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f_met:
        f_met.write(met_text)
        met_path = f_met.name
    try:
        result = rd_computer.validate_lexicon(LEXICON, sys_path, met_path)
        assert result is False
    finally:
        os.unlink(sys_path)
        os.unlink(met_path)
