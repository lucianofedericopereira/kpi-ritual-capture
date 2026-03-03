"""
Unit tests for v_scorer.py
Tests the V(m,O,t) formal model computations.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import v_scorer
from v_scorer import MetricScore, compute_drift, O_BUREAUCRATIC, C_THRESHOLD, R_THRESHOLD


def test_metric_score_basic_computation():
    score = MetricScore(metric="test", G=0.5, L=0.3, A=0.2, P=0.8, O=O_BUREAUCRATIC)
    assert 0.0 <= score.C <= 1.0
    assert 0.0 <= score.R <= 1.0
    assert 0.0 <= score.V <= 1.0


def test_p_eff_capped_at_one():
    # High P with pathological org (O=0.3) could push P_eff > 1
    score = MetricScore(metric="test", G=1.0, L=0.0, A=0.0, P=1.0, O=0.3)
    assert score.P_eff <= 1.0


def test_p_eff_scales_with_org_context():
    # Pathological org (O=0.3) should amplify pressure vs generative (O=1.0)
    s_pathological = MetricScore(metric="t", G=0.5, L=0.0, A=0.0, P=0.5, O=0.3)
    s_generative = MetricScore(metric="t", G=0.5, L=0.0, A=0.0, P=0.5, O=1.0)
    assert s_pathological.P_eff > s_generative.P_eff


def test_quadrant_valid():
    # High C, low R → VALID
    # R1=R2=R3=1.0 means "best for the metric" (no ritual capture)
    # R = 1 - mean(1,1,1) = 0.0 → low ritual capture
    score = MetricScore(metric="t", G=0.0, L=0.0, A=0.0, P=0.0, O=1.0,
                        R1=1.0, R2=1.0, R3=1.0)
    assert score.C >= C_THRESHOLD
    assert score.R <= R_THRESHOLD
    assert score.quadrant == "VALID"


def test_quadrant_ritual():
    # Low C, high R → RITUAL
    # R1=R2=R3=0.0 means "worst for the metric" (full ritual capture)
    # R = 1 - mean(0,0,0) = 1.0 → high ritual capture
    score = MetricScore(metric="t", G=1.0, L=1.0, A=1.0, P=1.0, O=0.3,
                        R1=0.0, R2=0.0, R3=0.0)
    assert score.C < C_THRESHOLD
    assert score.R > R_THRESHOLD
    assert score.quadrant == "RITUAL"


def test_v_score_formula():
    score = MetricScore(metric="t", G=0.0, L=0.0, A=0.0, P=0.0,
                        R1=0.0, R2=0.0, R3=0.0)
    # C should be 1.0, R should be 1.0, V = C * (1 - R) = 0.0
    # Wait: R1=R2=R3=0 means R = 1 - (0+0+0)/3 = 1.0
    # V = C * (1 - R) = 1.0 * (1 - 1.0) = 0.0
    assert abs(score.R - 1.0) < 0.001
    assert abs(score.V - (score.C * (1.0 - score.R))) < 0.001


def test_report_returns_string():
    score = MetricScore(metric="sprint_velocity", G=0.5, L=0.3, A=0.2, P=0.8)
    report = score.report()
    assert isinstance(report, str)
    assert "sprint_velocity" in report
    assert "C(m,O)" in report


def test_to_dict_keys():
    score = MetricScore(metric="test", G=0.1, L=0.2, A=0.3, P=0.4)
    d = score.to_dict()
    for key in ["metric", "period", "G", "L", "A", "P", "O", "C", "R", "V", "quadrant"]:
        assert key in d


def test_compute_drift_insufficient_data():
    score = MetricScore(metric="t", G=0.5, L=0.3, A=0.2, P=0.6)
    result = compute_drift([score])
    assert "insufficient" in result["drift"]


def test_compute_drift_degrading_pattern():
    s1 = MetricScore(metric="t", period="t1", G=0.1, L=0.1, A=0.1, P=0.3,
                     R1=0.8, R2=0.8, R3=0.8)
    s2 = MetricScore(metric="t", period="t2", G=0.9, L=0.8, A=0.7, P=0.9,
                     R1=0.1, R2=0.1, R3=0.1)
    result = compute_drift([s1, s2])
    assert "delta_C" in result
    assert "delta_R" in result
    assert "trajectory" in result
