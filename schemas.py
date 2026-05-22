"""
schemas.py — Data models and validation schemas for synthetic distillation outputs.

This module defines Pydantic models for:
- Individual synthetic training examples
- Finance-domain inputs and labels
- Batch generation metadata
- QA validation results

Customize these models for your target domain by adding or replacing the
domain-specific fields (e.g., swap FinanceInput for MedicalInput).
"""

from __future__ import annotations

import json
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class TaskType(str, Enum):
    CREDIT_RISK_REASONING = "credit_risk_reasoning"
    TRANSACTION_ANOMALY = "transaction_anomaly"
    FRAUD_REVIEW = "fraud_review"
    ADVERSE_ACTION_EXPLANATION = "adverse_action_explanation"
    CUSTOMER_SUPPORT = "customer_support"
    RISK_ASSESSMENT = "risk_assessment"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DecisionOutcome(str, Enum):
    APPROVED = "approved"
    DECLINED = "declined"
    PENDING_REVIEW = "pending_review"
    REFERRED = "referred"


# ---------------------------------------------------------------------------
# Finance-domain models
# ---------------------------------------------------------------------------

class FinanceInput(BaseModel):
    """Structured representation of a synthetic finance scenario."""

    applicant_id: str = Field(description="Synthetic applicant identifier (never real PII)")
    credit_score: int = Field(ge=300, le=850, description="Simulated credit score")
    annual_income_usd: float = Field(gt=0, description="Simulated annual income")
    debt_to_income_ratio: float = Field(ge=0.0, le=1.0)
    loan_amount_usd: float = Field(gt=0)
    loan_purpose: str
    months_employed: int = Field(ge=0)
    existing_defaults: int = Field(ge=0, default=0)
    num_open_accounts: int = Field(ge=0, default=1)
    recent_inquiries: int = Field(ge=0, default=0)

    @field_validator("applicant_id")
    @classmethod
    def applicant_must_be_synthetic(cls, v: str) -> str:
        if not v.startswith(("SYN-", "TEST-", "DEMO-")):
            raise ValueError("applicant_id must use a synthetic prefix (SYN-, TEST-, DEMO-)")
        return v


class FinanceLabel(BaseModel):
    """Ground-truth label for a finance decision scenario."""

    decision: DecisionOutcome
    risk_level: RiskLevel
    primary_reason: str = Field(min_length=10)
    contributing_factors: List[str] = Field(default_factory=list)
    recommended_action: Optional[str] = None


# ---------------------------------------------------------------------------
# Core distillation output models
# ---------------------------------------------------------------------------

class ConversationTurn(BaseModel):
    """A single turn in a multi-turn dialogue."""

    role: str = Field(pattern="^(user|assistant|system)$")
    content: str = Field(min_length=1)


class DistillationMetadata(BaseModel):
    """Metadata attached to each generated training example."""

    task_type: TaskType
    domain: str = "finance"
    model_used: str
    generation_timestamp: str
    seed: Optional[int] = None
    example_id: Optional[str] = None
    quality_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_synthetic: bool = True

    @field_validator("generation_timestamp")
    @classmethod
    def timestamp_must_be_valid(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v)
        except ValueError:
            raise ValueError(f"Invalid ISO timestamp: {v}")
        return v


class SyntheticExample(BaseModel):
    """
    A single fine-tuning record in Alpaca-style format.

    This is the canonical output unit written to JSONL files.
    Compatible with most fine-tuning frameworks (LLaMA-Factory, Axolotl, etc.).
    """

    instruction: str = Field(
        min_length=10,
        description="The task instruction given to the model",
    )
    input: str = Field(
        default="",
        description="Optional additional context or the user query",
    )
    output: str = Field(
        min_length=10,
        description="The expected model response",
    )
    metadata: DistillationMetadata

    def to_jsonl_line(self) -> str:
        """Serialize to a single JSONL line."""
        return json.dumps(self.model_dump(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SyntheticExample":
        return cls(**data)


# ---------------------------------------------------------------------------
# Batch and QA models
# ---------------------------------------------------------------------------

class GenerationBatch(BaseModel):
    """Tracks a single batch generation call."""

    batch_id: str
    task_type: TaskType
    examples_requested: int
    examples_generated: int = 0
    examples_rejected: int = 0
    rejection_reasons: List[str] = Field(default_factory=list)
    duration_seconds: float = 0.0
    model_used: str = ""


class QAResult(BaseModel):
    """Summary result from a QA validation run."""

    total_examples: int
    valid_count: int
    invalid_count: int
    empty_field_count: int
    blocked_term_count: int
    duplicate_count: int
    pass_rate: float = Field(ge=0.0, le=1.0)
    failures: List[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.pass_rate >= 0.8


# ---------------------------------------------------------------------------
# JSON Schema for Gemini response_schema (controlled generation)
# ---------------------------------------------------------------------------

FINANCE_EXAMPLE_SCHEMA = {
    "type": "object",
    "required": ["instruction", "input", "output"],
    "properties": {
        "instruction": {"type": "string", "minLength": 10},
        "input": {"type": "string"},
        "output": {"type": "string", "minLength": 10},
    },
    "additionalProperties": False,
}

FINANCE_BATCH_SCHEMA = {
    "type": "array",
    "items": FINANCE_EXAMPLE_SCHEMA,
    "minItems": 1,
    "maxItems": 20,
}
