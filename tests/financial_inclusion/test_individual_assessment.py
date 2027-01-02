from datetime import date
import re

from frontend.api.fi_analysis import (
    _dimension_rows,
    _dimension_extrema,
    _information_notes,
    _overall_dimension_score,
    _profile_individual,
    build_assessment_pdf,
)


def test_dimension_summary_handles_ties_and_only_calculates_overall_when_complete():
    scores = {
        "score_connectivity": 0.8,
        "score_financial_access": 0.2,
        "score_digital_financial_usage": 0.2,
        "score_digital_safety": 0.5,
        "score_financial_resilience": 0.2,
    }
    rows = _dimension_rows(scores)
    strongest, weakest = _dimension_extrema(rows)

    assert [row["Dimension"] for row in strongest] == ["Connectivity"]
    assert [row["Dimension"] for row in weakest] == [
        "Financial access",
        "Digital financial usage",
        "Financial resilience",
    ]
    assert _overall_dimension_score(rows) == 38.0
    assert _overall_dimension_score(rows[:-1] + [{"Dimension": "Financial resilience", "Score": None}]) is None


def test_recommendations_preserve_ties_at_the_priority_boundary():
    _profile_individual()
    from importlib import import_module

    explain = import_module("fi_profile_explanation").explain_inclusion_profile
    tied_scores = {
        "score_connectivity": 0.5,
        "score_financial_access": 0.5,
        "score_digital_financial_usage": 0.5,
        "score_digital_safety": 0.5,
        "score_financial_resilience": 0.5,
    }

    explanation = explain(tied_scores, cluster_id=0)

    assert len(explanation["suggested_actions"]) == 5
    assert len(explanation["lowest_scoring_dimensions"]) == 5


def test_assessment_pdf_uses_saved_profile_scores_without_identifier_fields():
    indicators = {
        "con1": 1,
        "internet_use": 1,
        "account": 1,
        "anydigpayment": 0,
        "con18": 2,
        "saved": 1,
        "fin24a": 2,
        "fin24b": 3,
    }
    result = _profile_individual()(indicators)

    pdf = build_assessment_pdf(result, indicators, date(2026, 10, 28))

    assert pdf.startswith(b"%PDF-")
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) >= 1
    assert b"wpid_random" not in pdf
    assert [row["Score"] for row in _dimension_rows(result["dimension_scores"])] == [
        result["dimension_scores"][name]
        for name in (
            "score_connectivity",
            "score_financial_access",
            "score_digital_financial_usage",
            "score_digital_safety",
            "score_financial_resilience",
        )
    ]


def test_assessment_pdf_represents_unavailable_scores_and_keeps_nonresponses_distinct():
    entries = {
        "con1": None,
        "internet_use": None,
        "account": 0,
        "anydigpayment": 1,
        "con18": None,
        "saved": 1,
        "fin24a": 4,
        "fin24b": 6,
    }
    result = {
        "status": "incomplete",
        "dimension_scores": {
            "score_connectivity": None,
            "score_financial_access": 0.0,
            "score_digital_financial_usage": 1.0,
            "score_digital_safety": None,
            "score_financial_resilience": None,
        },
    }

    pdf = build_assessment_pdf(result, entries, date(2026, 10, 28))
    notes = _information_notes(entries)

    assert pdf.startswith(b"%PDF-")
    assert _dimension_rows(result["dimension_scores"])[0]["Score"] is None
    assert any("Don't know" in note for note in notes)
    assert any("Prefer not to answer" in note for note in notes)
    assert sum("Not available" in note for note in notes) == 3
