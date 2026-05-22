"""Tests for schemas.py"""
import json
import pytest
from datetime import datetime, timezone

from schemas import (
    ConversationTurn,
    DecisionOutcome,
    DistillationMetadata,
    FinanceInput,
    FinanceLabel,
    GenerationBatch,
    QAResult,
    RiskLevel,
    SyntheticExample,
    TaskType,
    FINANCE_EXAMPLE_SCHEMA,
)


# ---------------------------------------------------------------------------
# FinanceInput
# ---------------------------------------------------------------------------

def test_finance_input_valid():
    fi = FinanceInput(
        applicant_id="SYN-12345",
        credit_score=720,
        annual_income_usd=65000,
        debt_to_income_ratio=0.32,
        loan_amount_usd=15000,
        loan_purpose="debt consolidation",
        months_employed=36,
    )
    assert fi.credit_score == 720
    assert fi.applicant_id == "SYN-12345"


def test_finance_input_requires_synthetic_prefix():
    with pytest.raises(Exception):
        FinanceInput(
            applicant_id="JOHN-DOE",  # must start with SYN-, TEST-, DEMO-
            credit_score=700,
            annual_income_usd=50000,
            debt_to_income_ratio=0.3,
            loan_amount_usd=10000,
            loan_purpose="travel",
            months_employed=12,
        )


def test_finance_input_credit_score_bounds():
    with pytest.raises(Exception):
        FinanceInput(
            applicant_id="SYN-00001",
            credit_score=900,  # above 850
            annual_income_usd=50000,
            debt_to_income_ratio=0.2,
            loan_amount_usd=5000,
            loan_purpose="education",
            months_employed=24,
        )


def test_finance_input_dti_bounds():
    with pytest.raises(Exception):
        FinanceInput(
            applicant_id="SYN-00002",
            credit_score=680,
            annual_income_usd=50000,
            debt_to_income_ratio=1.5,  # above 1.0
            loan_amount_usd=5000,
            loan_purpose="education",
            months_employed=24,
        )


# ---------------------------------------------------------------------------
# FinanceLabel
# ---------------------------------------------------------------------------

def test_finance_label_valid():
    label = FinanceLabel(
        decision=DecisionOutcome.DECLINED,
        risk_level=RiskLevel.HIGH,
        primary_reason="Debt-to-income ratio exceeds guidelines.",
        contributing_factors=["Low credit score", "Short employment history"],
        recommended_action="Refer for senior review",
    )
    assert label.decision == DecisionOutcome.DECLINED
    assert label.risk_level == RiskLevel.HIGH


# ---------------------------------------------------------------------------
# SyntheticExample
# ---------------------------------------------------------------------------

VALID_TIMESTAMP = datetime.now(timezone.utc).isoformat()

VALID_METADATA = {
    "task_type": "credit_risk_reasoning",
    "domain": "finance",
    "model_used": "gemini-1.5-flash",
    "generation_timestamp": VALID_TIMESTAMP,
    "seed": 42,
    "example_id": "test-001",
    "is_synthetic": True,
}


def test_synthetic_example_valid():
    ex = SyntheticExample(
        instruction="Evaluate this loan application.",
        input="Credit score: 700, DTI: 35%",
        output="Risk level: LOW. The applicant presents a solid profile with a good credit score and manageable DTI ratio.",
        metadata=DistillationMetadata(**VALID_METADATA),
    )
    assert ex.instruction.startswith("Evaluate")
    assert ex.metadata.domain == "finance"
    assert ex.metadata.is_synthetic is True


def test_synthetic_example_to_jsonl():
    ex = SyntheticExample(
        instruction="Analyze this transaction for fraud.",
        input="Amount: $4250, Country: AE, Hour: 02:00",
        output="High fraud risk. International wire transfer at 2 AM with unusual velocity.",
        metadata=DistillationMetadata(**VALID_METADATA),
    )
    line = ex.to_jsonl_line()
    parsed = json.loads(line)
    assert parsed["instruction"] == "Analyze this transaction for fraud."
    assert parsed["metadata"]["is_synthetic"] is True


def test_synthetic_example_instruction_too_short():
    with pytest.raises(Exception):
        SyntheticExample(
            instruction="Hi",  # too short (min_length=10)
            input="",
            output="Some detailed response that is long enough.",
            metadata=DistillationMetadata(**VALID_METADATA),
        )


def test_synthetic_example_output_too_short():
    with pytest.raises(Exception):
        SyntheticExample(
            instruction="Evaluate this loan application for risk.",
            input="",
            output="ok",  # too short
            metadata=DistillationMetadata(**VALID_METADATA),
        )


# ---------------------------------------------------------------------------
# DistillationMetadata
# ---------------------------------------------------------------------------

def test_metadata_invalid_timestamp():
    with pytest.raises(Exception):
        DistillationMetadata(
            task_type="credit_risk_reasoning",
            domain="finance",
            model_used="gemini-1.5-flash",
            generation_timestamp="not-a-timestamp",
        )


def test_metadata_quality_score_bounds():
    with pytest.raises(Exception):
        DistillationMetadata(
            task_type="credit_risk_reasoning",
            domain="finance",
            model_used="gemini-1.5-flash",
            generation_timestamp=VALID_TIMESTAMP,
            quality_score=1.5,  # above 1.0
        )


# ---------------------------------------------------------------------------
# QAResult
# ---------------------------------------------------------------------------

def test_qa_result_passed():
    result = QAResult(
        total_examples=100,
        valid_count=90,
        invalid_count=10,
        empty_field_count=2,
        blocked_term_count=0,
        duplicate_count=3,
        pass_rate=0.90,
    )
    assert result.passed is True


def test_qa_result_failed():
    result = QAResult(
        total_examples=100,
        valid_count=70,
        invalid_count=30,
        empty_field_count=5,
        blocked_term_count=2,
        duplicate_count=8,
        pass_rate=0.70,
    )
    assert result.passed is False


# ---------------------------------------------------------------------------
# FINANCE_EXAMPLE_SCHEMA
# ---------------------------------------------------------------------------

def test_finance_example_schema_structure():
    assert FINANCE_EXAMPLE_SCHEMA["type"] == "object"
    assert "instruction" in FINANCE_EXAMPLE_SCHEMA["properties"]
    assert "output" in FINANCE_EXAMPLE_SCHEMA["properties"]
