"""Tests for templates.py"""
import pytest

from templates import (
    TASK_REGISTRY,
    build_adverse_action_prompt,
    build_credit_risk_prompt,
    build_customer_support_prompt,
    build_fraud_review_prompt,
    build_risk_assessment_prompt,
    build_transaction_anomaly_prompt,
    get_prompt_for_task,
    list_task_types,
    make_finance_scenario,
    make_transaction_scenario,
)


# ---------------------------------------------------------------------------
# Scenario generators
# ---------------------------------------------------------------------------

def test_make_finance_scenario_fields():
    s = make_finance_scenario()
    assert "applicant_id" in s
    assert "credit_score" in s
    assert "annual_income_usd" in s
    assert "debt_to_income_ratio" in s
    assert "loan_amount_usd" in s
    assert "loan_purpose" in s
    assert "months_employed" in s
    assert s["applicant_id"].startswith("SYN-")


def test_make_finance_scenario_ranges():
    for _ in range(20):
        s = make_finance_scenario()
        assert 300 <= s["credit_score"] <= 850
        assert 0.0 <= s["debt_to_income_ratio"] <= 1.0
        assert s["loan_amount_usd"] > 0
        assert s["annual_income_usd"] > 0
        assert s["months_employed"] >= 0


def test_make_transaction_scenario_fields():
    t = make_transaction_scenario()
    assert "transaction_id" in t
    assert "account_id" in t
    assert "amount_usd" in t
    assert "merchant_category" in t
    assert "country" in t
    assert t["transaction_id"].startswith("TXN-")


# ---------------------------------------------------------------------------
# Prompt builders — return non-empty (system, user) tuples
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("builder", [
    build_credit_risk_prompt,
    build_transaction_anomaly_prompt,
    build_fraud_review_prompt,
    build_adverse_action_prompt,
    build_customer_support_prompt,
    build_risk_assessment_prompt,
])
def test_prompt_builder_returns_non_empty(builder):
    system, user = builder()
    assert isinstance(system, str) and len(system.strip()) >= 20, "system prompt too short"
    assert isinstance(user, str) and len(user.strip()) >= 20, "user prompt too short"


def test_credit_risk_prompt_contains_scenario_data():
    scenario = make_finance_scenario()
    system, user = build_credit_risk_prompt(scenario)
    assert scenario["applicant_id"] in user
    assert str(scenario["credit_score"]) in user


def test_transaction_anomaly_prompt_contains_scenario_data():
    scenario = make_transaction_scenario()
    system, user = build_transaction_anomaly_prompt(scenario)
    assert scenario["transaction_id"] in user
    assert scenario["merchant_category"] in user


def test_fraud_review_prompt_contains_scenario_data():
    scenario = make_transaction_scenario()
    system, user = build_fraud_review_prompt(scenario)
    assert scenario["transaction_id"] in user


def test_adverse_action_prompt_contains_scenario_data():
    scenario = make_finance_scenario()
    system, user = build_adverse_action_prompt(scenario)
    assert scenario["applicant_id"] in user


# ---------------------------------------------------------------------------
# TASK_REGISTRY
# ---------------------------------------------------------------------------

def test_task_registry_non_empty():
    assert len(TASK_REGISTRY) >= 4


def test_list_task_types_matches_registry():
    types = list_task_types()
    assert set(types) == set(TASK_REGISTRY.keys())


def test_get_prompt_for_task_all_registered():
    for task_type in list_task_types():
        system, user = get_prompt_for_task(task_type)
        assert len(system.strip()) > 10, f"Empty system for {task_type}"
        assert len(user.strip()) > 10, f"Empty user for {task_type}"


def test_get_prompt_for_task_unknown_raises():
    with pytest.raises(KeyError):
        get_prompt_for_task("nonexistent_task_xyz")


# ---------------------------------------------------------------------------
# Check that no private or internal terms appear in generated prompts
# ---------------------------------------------------------------------------

FORBIDDEN_TERMS = [
    "AFRIKABAL", "AfricaVal", "AfrikaVal", "ANHUR", "OMNI", "AXK", "Axion",
]

def test_no_internal_terms_in_prompts():
    for task_type in list_task_types():
        system, user = get_prompt_for_task(task_type)
        combined = (system + user).lower()
        for term in FORBIDDEN_TERMS:
            assert term.lower() not in combined, (
                f"Internal term '{term}' found in prompts for task '{task_type}'"
            )
