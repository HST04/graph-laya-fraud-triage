"""
slice_5/tests/test_questions.py
Unit tests for Laya typed questions specifications and validators.
"""

import pytest
import laya

from src.decision.questions import (
    TRIAGE_QUESTIONS,
    TRIAGE_CATEGORY_CRITERIA,
    URGENCY_SCORE_CRITERIA,
    FREEZE_ACCOUNT_INSTRUCTION,
    build_fraud_triage_questions,
    validate_laya_questions,
)


def test_triage_questions_structure():
    """Validates that default TRIAGE_QUESTIONS contains all required decision heads."""
    assert "triage_category" in TRIAGE_QUESTIONS
    assert "urgency_score" in TRIAGE_QUESTIONS
    assert "freeze_account" in TRIAGE_QUESTIONS

    # 1. Choice head verification
    choice_q = TRIAGE_QUESTIONS["triage_category"]
    assert choice_q["type"] == "choice"
    assert isinstance(choice_q["instructions"], str) and len(choice_q["instructions"]) > 0
    assert isinstance(choice_q["criteria"], dict)
    assert set(choice_q["criteria"].keys()) == {"Low", "Medium", "High", "Critical"}

    # 2. Score head verification
    score_q = TRIAGE_QUESTIONS["urgency_score"]
    assert score_q["type"] == "score"
    assert isinstance(score_q["instructions"], str) and len(score_q["instructions"]) > 0
    assert isinstance(score_q["criteria"], list)
    assert len(score_q["criteria"]) == 5

    # 3. Noul head verification
    noul_q = TRIAGE_QUESTIONS["freeze_account"]
    assert noul_q["type"] == "noul"
    assert isinstance(noul_q["instructions"], str) and len(noul_q["instructions"]) > 0


def test_validate_laya_questions_success():
    """Validates that canonical questions pass schema validation."""
    assert validate_laya_questions(TRIAGE_QUESTIONS) is True


def test_custom_question_builder():
    """Tests building questions with custom criteria overrides."""
    custom_choice = {"Low": "Safe", "Critical": "Dangerous"}
    custom_score = ["Mild", "Severe"]
    custom_freeze = "Freeze now?"

    custom_q = build_fraud_triage_questions(
        custom_choice_criteria=custom_choice,
        custom_urgency_criteria=custom_score,
        custom_freeze_instruction=custom_freeze,
    )

    assert custom_q["triage_category"]["criteria"] == custom_choice
    assert custom_q["urgency_score"]["criteria"] == custom_score
    assert custom_q["freeze_account"]["instructions"] == custom_freeze
    assert validate_laya_questions(custom_q) is True


def test_validate_questions_empty():
    """Validates that an empty question dictionary raises ValueError."""
    with pytest.raises(ValueError, match="non-empty dictionary"):
        validate_laya_questions({})

    with pytest.raises(ValueError, match="non-empty dictionary"):
        validate_laya_questions("not a dict")  # type: ignore


def test_validate_questions_invalid_type():
    """Validates that questions with invalid types raise ValueError."""
    bad_q = {
        "bad_q": {
            "type": "unsupported_type",
            "instructions": "Do something",
        }
    }
    with pytest.raises(ValueError, match="invalid type"):
        validate_laya_questions(bad_q)


def test_validate_choice_criteria_errors():
    """Tests validation errors on malformed choice question criteria."""
    # Criteria not a dict
    with pytest.raises(ValueError, match="criteria"):
        validate_laya_questions({
            "test": {
                "type": "choice",
                "instructions": "Choose one",
                "criteria": ["Opt1", "Opt2"],
            }
        })

    # Fewer than 2 options
    with pytest.raises(ValueError, match="at least 2 options"):
        validate_laya_questions({
            "test": {
                "type": "choice",
                "instructions": "Choose one",
                "criteria": {"SingleOption": "Only one"},
            }
        })

    # Empty option description
    with pytest.raises(ValueError, match="non-empty description"):
        validate_laya_questions({
            "test": {
                "type": "choice",
                "instructions": "Choose one",
                "criteria": {"Opt1": "Desc1", "Opt2": ""},
            }
        })


def test_validate_score_criteria_errors():
    """Tests validation errors on malformed score question criteria."""
    # Criteria not a list
    with pytest.raises(ValueError, match="criteria"):
        validate_laya_questions({
            "test": {
                "type": "score",
                "instructions": "Rate from 1 to 5",
                "criteria": {"1": "Level 1"},
            }
        })

    # Fewer than 2 levels
    with pytest.raises(ValueError, match="at least 2 ordered levels"):
        validate_laya_questions({
            "test": {
                "type": "score",
                "instructions": "Rate from 1 to 5",
                "criteria": ["Level 1"],
            }
        })

    # Empty level string
    with pytest.raises(ValueError, match="non-empty string"):
        validate_laya_questions({
            "test": {
                "type": "score",
                "instructions": "Rate from 1 to 5",
                "criteria": ["Level 1", ""],
            }
        })


def test_laya_qtypes_compatibility():
    """Verifies that all question types match installed laya.QTYPES constants."""
    for qid, spec in TRIAGE_QUESTIONS.items():
        qtype = spec["type"]
        assert qtype in laya.QTYPES
