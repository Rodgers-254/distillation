"""
templates.py — Domain-specific prompt templates for synthetic data generation.

This module contains the prompt engineering layer. Each function returns a
(system_prompt, user_prompt) tuple that is sent to the LLM for generation.

CUSTOMIZATION:
  To adapt this to another domain (medical, legal, logistics, etc.):
  1. Replace or extend the TASK_REGISTRY with domain-specific task builders.
  2. Update system prompts to reflect the new domain's tone and constraints.
  3. Add domain-specific scenario generators below.

Current domain: FINANCE
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# System prompt constants
# ---------------------------------------------------------------------------

SYSTEM_FINANCE_ANALYST = (
    "You are a financial analyst assistant. Your role is to explain complex financial "
    "decisions and risk assessments in clear, professional language. Your explanations "
    "are educational and illustrative — they are based on synthetic scenarios and do "
    "not represent real financial advice or real customer decisions."
)

SYSTEM_CREDIT_ANALYST = (
    "You are a credit risk analyst assistant. You evaluate synthetic loan applications "
    "and provide structured reasoning about creditworthiness. All scenarios and "
    "applicants are entirely fictitious and for training purposes only."
)

SYSTEM_FRAUD_ANALYST = (
    "You are a fraud detection specialist. You analyze transaction patterns and "
    "provide clear explanations of anomaly indicators. All transaction data is "
    "synthetically generated and does not represent real individuals or accounts."
)

SYSTEM_CUSTOMER_SUPPORT = (
    "You are a helpful financial services customer support agent. You explain "
    "financial decisions to customers in simple, empathetic language. Scenarios "
    "are synthetic examples used for training AI assistants."
)


# ---------------------------------------------------------------------------
# Synthetic scenario generators
# ---------------------------------------------------------------------------

def _rand_credit_score() -> int:
    buckets = [(300, 579, 0.15), (580, 669, 0.25), (670, 739, 0.30),
               (740, 799, 0.20), (800, 850, 0.10)]
    r = random.random()
    cumulative = 0.0
    for lo, hi, weight in buckets:
        cumulative += weight
        if r <= cumulative:
            return random.randint(lo, hi)
    return random.randint(670, 739)


def _rand_income() -> int:
    return random.choice([28000, 35000, 42000, 55000, 68000, 82000, 95000,
                          110000, 140000, 175000, 220000])


def _rand_loan_purpose() -> str:
    return random.choice([
        "home improvement", "debt consolidation", "vehicle purchase",
        "medical expenses", "business startup", "education",
        "emergency fund", "travel", "wedding expenses",
    ])


def _rand_applicant_id() -> str:
    return f"SYN-{random.randint(10000, 99999)}"


def _rand_months_employed() -> int:
    return random.randint(0, 240)


def _rand_dti() -> float:
    return round(random.uniform(0.05, 0.65), 2)


def _rand_loan_amount() -> int:
    return random.choice([5000, 8000, 12000, 18000, 25000, 35000, 50000,
                          75000, 100000, 150000])


def make_finance_scenario() -> Dict:
    """Generate a synthetic finance applicant scenario dict."""
    credit_score = _rand_credit_score()
    income = _rand_income()
    dti = _rand_dti()
    loan_amount = _rand_loan_amount()
    months_employed = _rand_months_employed()
    defaults = random.choices([0, 0, 0, 1, 2], weights=[60, 15, 10, 10, 5])[0]
    inquiries = random.randint(0, 8)

    return {
        "applicant_id": _rand_applicant_id(),
        "credit_score": credit_score,
        "annual_income_usd": income,
        "debt_to_income_ratio": dti,
        "loan_amount_usd": loan_amount,
        "loan_purpose": _rand_loan_purpose(),
        "months_employed": months_employed,
        "existing_defaults": defaults,
        "num_open_accounts": random.randint(1, 12),
        "recent_inquiries": inquiries,
    }


def make_transaction_scenario() -> Dict:
    """Generate a synthetic transaction for anomaly/fraud analysis."""
    return {
        "transaction_id": f"TXN-{random.randint(100000, 999999)}",
        "account_id": f"ACC-{random.randint(10000, 99999)}",
        "amount_usd": round(random.uniform(10, 15000), 2),
        "merchant_category": random.choice([
            "grocery", "gas_station", "online_retail", "restaurant",
            "electronics", "travel", "atm_withdrawal", "wire_transfer",
            "cryptocurrency_exchange", "foreign_merchant",
        ]),
        "country": random.choice(["US", "US", "US", "US", "GB", "DE", "NG", "SG", "AE"]),
        "is_international": random.random() < 0.2,
        "hour_of_day": random.randint(0, 23),
        "days_since_last_transaction": random.randint(0, 30),
        "velocity_last_24h": random.randint(0, 15),
    }


# ---------------------------------------------------------------------------
# Task-specific prompt builders
# Each returns (system_prompt: str, user_prompt: str)
# ---------------------------------------------------------------------------

def build_credit_risk_prompt(scenario: Optional[Dict] = None) -> Tuple[str, str]:
    """Generate a credit risk reasoning prompt."""
    if scenario is None:
        scenario = make_finance_scenario()

    system = SYSTEM_CREDIT_ANALYST
    user = (
        f"Evaluate the following synthetic loan application and provide structured "
        f"reasoning about the applicant's creditworthiness.\n\n"
        f"Applicant ID: {scenario['applicant_id']}\n"
        f"Credit Score: {scenario['credit_score']}\n"
        f"Annual Income: ${scenario['annual_income_usd']:,.0f}\n"
        f"Debt-to-Income Ratio: {scenario['debt_to_income_ratio']:.0%}\n"
        f"Loan Amount Requested: ${scenario['loan_amount_usd']:,.0f}\n"
        f"Loan Purpose: {scenario['loan_purpose']}\n"
        f"Months Employed: {scenario['months_employed']}\n"
        f"Existing Defaults: {scenario['existing_defaults']}\n"
        f"Open Accounts: {scenario['num_open_accounts']}\n"
        f"Recent Credit Inquiries (6 months): {scenario['recent_inquiries']}\n\n"
        f"Provide: (1) a risk level assessment (low/medium/high/critical), "
        f"(2) the primary deciding factor, (3) two or three contributing factors, "
        f"and (4) a recommended action."
    )
    return system, user


def build_transaction_anomaly_prompt(scenario: Optional[Dict] = None) -> Tuple[str, str]:
    """Generate a transaction anomaly detection prompt."""
    if scenario is None:
        scenario = make_transaction_scenario()

    system = SYSTEM_FRAUD_ANALYST
    intl_flag = "YES" if scenario["is_international"] else "NO"
    user = (
        f"Review the following synthetic transaction for anomaly indicators.\n\n"
        f"Transaction ID: {scenario['transaction_id']}\n"
        f"Account ID: {scenario['account_id']}\n"
        f"Amount: ${scenario['amount_usd']:,.2f}\n"
        f"Merchant Category: {scenario['merchant_category']}\n"
        f"Country: {scenario['country']}\n"
        f"International Transaction: {intl_flag}\n"
        f"Hour of Day: {scenario['hour_of_day']:02d}:00\n"
        f"Days Since Last Transaction: {scenario['days_since_last_transaction']}\n"
        f"Transaction Velocity (last 24 h): {scenario['velocity_last_24h']}\n\n"
        f"Identify any anomaly indicators, explain why they are suspicious or benign, "
        f"and recommend whether to flag, block, or allow this transaction."
    )
    return system, user


def build_fraud_review_prompt(scenario: Optional[Dict] = None) -> Tuple[str, str]:
    """Generate a fraud review decision prompt."""
    if scenario is None:
        scenario = make_transaction_scenario()

    system = SYSTEM_FRAUD_ANALYST
    intl_flag = "YES" if scenario["is_international"] else "NO"
    user = (
        f"A fraud alert has been triggered for the following synthetic transaction. "
        f"Write a structured fraud review explanation.\n\n"
        f"Transaction ID: {scenario['transaction_id']}\n"
        f"Amount: ${scenario['amount_usd']:,.2f}\n"
        f"Merchant Category: {scenario['merchant_category']}\n"
        f"International: {intl_flag}\n"
        f"Transaction Velocity (last 24 h): {scenario['velocity_last_24h']}\n"
        f"Hour of Day: {scenario['hour_of_day']:02d}:00\n\n"
        f"Provide: fraud risk assessment, the key signals triggering the alert, "
        f"and a recommended action (approve / step-up authentication / decline / escalate)."
    )
    return system, user


def build_adverse_action_prompt(scenario: Optional[Dict] = None) -> Tuple[str, str]:
    """Generate an adverse action explanation (regulatory-style)."""
    if scenario is None:
        scenario = make_finance_scenario()

    system = SYSTEM_FINANCE_ANALYST
    user = (
        f"Write a professional adverse action explanation letter for the following "
        f"synthetic declined loan application. The letter should be clear, professional, "
        f"and compliant in tone with standard fair-lending communication guidelines.\n\n"
        f"Applicant ID: {scenario['applicant_id']}\n"
        f"Credit Score: {scenario['credit_score']}\n"
        f"Debt-to-Income Ratio: {scenario['debt_to_income_ratio']:.0%}\n"
        f"Loan Amount Requested: ${scenario['loan_amount_usd']:,.0f}\n"
        f"Existing Defaults: {scenario['existing_defaults']}\n\n"
        f"Include: the primary reason for decline, two secondary factors, "
        f"and a brief note on steps the applicant could take to improve their profile."
    )
    return system, user


def build_customer_support_prompt(scenario: Optional[Dict] = None) -> Tuple[str, str]:
    """Generate a customer support response for a financial decision query."""
    if scenario is None:
        scenario = make_finance_scenario()

    questions = [
        f"Why was my loan application for ${scenario['loan_amount_usd']:,.0f} declined?",
        f"Can you explain my credit risk assessment in simple terms?",
        f"What can I do to improve my chances of loan approval next time?",
        f"I have a DTI of {scenario['debt_to_income_ratio']:.0%} — is that too high?",
        f"How does my credit score of {scenario['credit_score']} affect my loan options?",
    ]
    question = random.choice(questions)

    system = SYSTEM_CUSTOMER_SUPPORT
    user = (
        f"A customer is asking the following question about their financial profile. "
        f"Provide a helpful, empathetic, and clear response.\n\n"
        f"Customer Question: {question}\n\n"
        f"Customer Profile Context:\n"
        f"  Credit Score: {scenario['credit_score']}\n"
        f"  Annual Income: ${scenario['annual_income_usd']:,.0f}\n"
        f"  DTI Ratio: {scenario['debt_to_income_ratio']:.0%}\n"
        f"  Months Employed: {scenario['months_employed']}\n\n"
        f"Keep your response under 200 words and avoid financial jargon."
    )
    return system, user


def build_risk_assessment_prompt(scenario: Optional[Dict] = None) -> Tuple[str, str]:
    """Generate a structured portfolio risk assessment prompt."""
    if scenario is None:
        scenario = make_finance_scenario()

    system = SYSTEM_FINANCE_ANALYST
    user = (
        f"Produce a structured risk assessment summary for the following synthetic "
        f"financial profile. Format the response as a short professional memo.\n\n"
        f"Profile ID: {scenario['applicant_id']}\n"
        f"Credit Score: {scenario['credit_score']}\n"
        f"Annual Income: ${scenario['annual_income_usd']:,.0f}\n"
        f"DTI Ratio: {scenario['debt_to_income_ratio']:.0%}\n"
        f"Months Employed: {scenario['months_employed']}\n"
        f"Existing Defaults: {scenario['existing_defaults']}\n"
        f"Recent Inquiries: {scenario['recent_inquiries']}\n\n"
        f"Include: overall risk rating, three key risk drivers, one mitigating factor "
        f"if present, and a one-sentence overall assessment."
    )
    return system, user


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

TASK_REGISTRY: Dict[str, callable] = {
    "credit_risk_reasoning": build_credit_risk_prompt,
    "transaction_anomaly": build_transaction_anomaly_prompt,
    "fraud_review": build_fraud_review_prompt,
    "adverse_action_explanation": build_adverse_action_prompt,
    "customer_support": build_customer_support_prompt,
    "risk_assessment": build_risk_assessment_prompt,
}


def get_prompt_for_task(task_type: str, scenario: Optional[Dict] = None) -> Tuple[str, str]:
    """
    Return (system_prompt, user_prompt) for the given task type.

    Raises KeyError if task_type is not in TASK_REGISTRY.
    """
    if task_type not in TASK_REGISTRY:
        raise KeyError(
            f"Unknown task type: '{task_type}'. "
            f"Available: {list(TASK_REGISTRY.keys())}"
        )
    return TASK_REGISTRY[task_type](scenario)


def list_task_types() -> List[str]:
    """Return all registered task type names."""
    return list(TASK_REGISTRY.keys())
