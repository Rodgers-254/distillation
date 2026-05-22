# Customization Guide

This guide explains how to adapt the distillation toolkit from the finance example to any domain: medical, legal, insurance, logistics, education, or cybersecurity.

## The Three Files You Customize

| File | What to change |
|------|---------------|
| `templates.py` | Domain-specific scenarios and prompt builders |
| `schemas.py` | Domain-specific Pydantic models and field validation |
| `config.yaml` | Domain name, task weights, model settings |

---

## Medical / Clinical Domain

### `templates.py`
Replace `make_finance_scenario()` with a function that generates:
- Synthetic patient demographics (age range, synthetic ID only, no real names)
- Simulated symptom clusters
- Lab value ranges (normal and abnormal)
- Medication lists (generic names only)

Replace prompt builders with:
- `build_differential_diagnosis_prompt()` — given symptoms, suggest differentials
- `build_triage_priority_prompt()` — assess urgency level
- `build_medication_explanation_prompt()` — plain-language drug info
- `build_discharge_summary_prompt()` — structured synthetic discharge notes

```python
SYSTEM_CLINICAL = (
    "You are a medical education assistant. All clinical scenarios are entirely synthetic "
    "and created for training AI assistants. They do not represent real patients or cases. "
    "Do not provide real medical advice."
)
```

### `schemas.py`
Add:
```python
class MedicalInput(BaseModel):
    patient_id: str  # must use SYNTH- prefix
    age_range: str   # e.g. "40-50"
    symptoms: List[str]
    vitals: Dict[str, float]
    relevant_history: List[str]

class ClinicalLabel(BaseModel):
    triage_level: str  # immediate / urgent / semi-urgent / non-urgent
    primary_differentials: List[str]
    recommended_workup: List[str]
```

### `config.yaml`
```yaml
domain: medical
generation:
  task_weights:
    differential_diagnosis: 0.30
    triage_assessment: 0.25
    medication_explanation: 0.25
    discharge_summary: 0.20
```

**Safety note**: Medical data generation requires careful review by qualified clinicians before any model trained on it is used in patient-facing applications. See `docs/safety_notes.md`.

---

## Legal Domain

### `templates.py`
Add scenario generators for:
- Contract clause review (with fictional parties: "Party A", "Party B")
- Case summary generation (synthetic case facts)
- Regulatory compliance checking
- Legal document plain-language explanation

```python
SYSTEM_LEGAL_ASSISTANT = (
    "You are a legal research assistant. All scenarios are synthetic examples "
    "created for training. This content does not constitute legal advice."
)
```

### `schemas.py`
```python
class LegalInput(BaseModel):
    case_id: str   # CASE-SYNTH-xxxxx
    jurisdiction: str
    legal_area: str  # contract / tort / regulatory / IP
    facts: str
    relevant_statute: Optional[str]

class LegalLabel(BaseModel):
    legal_issue: str
    applicable_rules: List[str]
    analysis: str
    conclusion: str
```

### `config.yaml`
```yaml
domain: legal
generation:
  task_weights:
    contract_review: 0.30
    case_analysis: 0.25
    compliance_check: 0.25
    plain_language_explanation: 0.20
```

---

## Insurance Domain

### `templates.py`
Scenario generators:
- Property claim scenarios (synthetic policy numbers, synthetic property addresses like "123 Synthetic St")
- Life insurance underwriting scenarios
- Auto claim assessment
- Coverage determination

### `schemas.py`
```python
class InsuranceInput(BaseModel):
    policy_id: str       # SYN-POL-xxxxx
    claim_type: str      # property / auto / life / health
    claimed_amount: float
    policy_limit: float
    incident_description: str
    days_since_incident: int

class InsuranceLabel(BaseModel):
    coverage_determination: str  # covered / partial / excluded
    primary_reason: str
    applicable_clauses: List[str]
    recommended_settlement: Optional[float]
```

---

## Logistics / Supply Chain Domain

### `templates.py`
Scenario generators:
- Shipment delay analysis
- Route optimization explanations
- Customs compliance assessment
- Warehouse inventory discrepancy review

```python
SYSTEM_LOGISTICS = (
    "You are a logistics operations assistant. All shipment data and scenarios "
    "are synthetic examples for training purposes."
)
```

### `schemas.py`
```python
class LogisticsInput(BaseModel):
    shipment_id: str     # SHIP-SYNTH-xxxxx
    origin_country: str
    destination_country: str
    cargo_type: str
    weight_kg: float
    declared_value_usd: float
    days_in_transit: int
    customs_status: str

class LogisticsLabel(BaseModel):
    risk_flags: List[str]
    recommended_action: str
    estimated_delay_days: Optional[int]
```

---

## Education Domain

### `templates.py`
Scenario generators:
- Student performance explanation
- Curriculum gap analysis
- Learning difficulty identification
- Adaptive feedback generation

```python
SYSTEM_EDUCATION = (
    "You are an educational AI assistant. All student data is entirely synthetic "
    "and for demonstration purposes only. No real student records are used."
)
```

### `schemas.py`
```python
class StudentInput(BaseModel):
    student_id: str     # STU-SYNTH-xxxxx
    grade_level: str
    subject: str
    recent_scores: List[float]
    learning_objectives: List[str]

class EducationLabel(BaseModel):
    performance_level: str  # exceeding / meeting / approaching / below
    identified_gaps: List[str]
    recommended_interventions: List[str]
```

---

## Cybersecurity Domain

### `templates.py`
Scenario generators:
- Alert triage (synthetic log entries — no real IP ranges, no real CVEs in context)
- Incident response playbook generation
- Vulnerability explanation (generic CWE categories)
- Security awareness training content

```python
SYSTEM_SECURITY_ANALYST = (
    "You are a cybersecurity education assistant. All threat scenarios are "
    "synthetic and illustrative. Do not generate functional exploit code."
)
```

### `schemas.py`
```python
class SecurityAlertInput(BaseModel):
    alert_id: str         # ALT-SYNTH-xxxxx
    alert_type: str       # phishing / malware / bruteforce / exfiltration
    severity: str         # low / medium / high / critical
    source_indicator: str # generic pattern, no real IPs
    affected_asset_type: str  # workstation / server / network / cloud

class SecurityLabel(BaseModel):
    triage_decision: str  # true_positive / false_positive / investigate
    confidence: float
    recommended_response: List[str]
    escalate: bool
```

**Security note**: Do not generate functional exploit code, real CVE proof-of-concept details, or working malware samples. Generated data should support defensive education and detection training only.

---

## Public Sector / Government Domain

### `templates.py`
- Benefits eligibility assessment
- Permit application review
- Regulatory compliance explanation
- Public records request handling

### General Rules for Any Domain

1. Always prefix synthetic IDs to make their artificial nature explicit (SYN-, DEMO-, TEST-, SYNTH-)
2. Use realistic ranges but not real values
3. Add a domain disclaimer to every system prompt
4. Update `config.yaml` with the new domain name and task weights
5. Run `python scripts/sanitize_scan.py` before any commit to verify no real data leaked in
