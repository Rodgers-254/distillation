# Distillation — Synthetic Fine-Tuning Data Generator

A reusable starter kit for generating synthetic fine-tuning datasets through **LLM distillation** using the Google Gemini API.

Domain example: **Finance** (credit risk, fraud detection, adverse action explanations, customer support).

Easily adaptable to: medical, legal, insurance, logistics, education, cybersecurity, and any other structured domain.

---

## What Is LLM Distillation?

LLM distillation uses a powerful teacher model (here, Gemini) to generate high-quality synthetic training examples that a smaller student model can then learn from. This allows you to:

- Create domain-specific fine-tuning datasets without labeling real data.
- Bootstrap AI assistants for specialized industries.
- Maintain full control over data quality and content policy.
- Avoid the privacy risks of using real customer or patient data.

---

## Repository Structure

```
.
├── README.md                    # This file
├── LICENSE                      # MIT License
├── .gitignore
├── requirements.txt
├── config.yaml                  # Runtime settings — model, tasks, output paths
├── templates.py                 # Domain prompts and scenario generators (CUSTOMIZE THIS)
├── schemas.py                   # Pydantic data models and validation (CUSTOMIZE THIS)
├── generate_gemini_distill.py   # Generation engine — runs the pipeline
├── qa_check.py                  # Post-generation validation utility
├── outputs/
│   └── .gitkeep                 # Generated JSONL files go here (gitignored)
├── examples/
│   └── finance_sample.jsonl     # Hand-crafted finance examples for reference
├── docs/
│   ├── architecture.md          # Full pipeline diagram and component descriptions
│   ├── customization_guide.md   # How to adapt to medical, legal, logistics, etc.
│   └── safety_notes.md          # Safety guidance for high-stakes domains
├── scripts/
│   └── sanitize_scan.py         # Pre-commit scanner for secrets and internal terms
└── tests/
    ├── test_schemas.py
    ├── test_templates.py
    ├── test_generator_import.py
    └── test_sanitize_scan.py
```

---

## File Responsibilities

### `templates.py` — Domain Customization Layer
Defines **prompt templates** and **synthetic scenario generators** for each task type.

For the finance domain, this includes:
- Credit risk reasoning prompts
- Transaction anomaly detection prompts
- Fraud review prompts
- Adverse action explanation prompts
- Customer support response prompts
- Risk assessment prompts

**This is the first file you change when adapting to a new domain.**

### `schemas.py` — Data Contract Layer
Defines **Pydantic models** for all data structures:
- `SyntheticExample` — the canonical JSONL record written to disk
- `FinanceInput` / `FinanceLabel` — domain-specific field models
- `DistillationMetadata` — tracks provenance of each generated example
- `QAResult` — validation report structure

**Update these models when adding new domain-specific fields.**

### `generate_gemini_distill.py` — Generation Engine
Orchestrates the full pipeline:
1. Loads `config.yaml`
2. Resolves API key from environment variable
3. Selects task types by configured weights
4. Builds prompts from `templates.py`
5. Calls Gemini with retry/backoff logic
6. Validates outputs against `schemas.py`
7. Deduplicates by content fingerprint
8. Writes to `outputs/train.jsonl` and `outputs/eval.jsonl`

**Generally you do not need to modify this file.**

### `config.yaml` — Runtime Settings
Controls all generation parameters:
- LLM model name and generation settings
- Task type distribution weights
- Total examples, batch size, train/eval split
- Output paths and quality thresholds

---

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/Rodgers-254/distillation
cd distillation
pip install -r requirements.txt
```

### 2. Set your API key

```bash
# Linux / macOS
export GEMINI_API_KEY=AIza...

# Windows (PowerShell)
$env:GEMINI_API_KEY = "AIza..."

# Or create a local .env file (never commit this):
# GEMINI_API_KEY=AIza...
```

Get a free API key at [Google AI Studio](https://aistudio.google.com/).

### 3. Review configuration

Open `config.yaml` and adjust:
- `generation.total_examples` — how many examples to generate
- `generation.task_weights` — distribution across task types
- `gemini.model` — which Gemini model to use

### 4. Run generation

```bash
python generate_gemini_distill.py
```

Generated files appear in `outputs/`:
- `outputs/train.jsonl` — training split
- `outputs/eval.jsonl` — evaluation split

### 5. Validate outputs

```bash
python qa_check.py
```

### 6. Run tests

```bash
python -m pytest -q
```

---

## Output Format

Each line of the generated JSONL is an Alpaca-style record:

```json
{
  "instruction": "Evaluate this loan application and provide a structured risk assessment.",
  "input": "Credit Score: 612, DTI: 48%, Loan Amount: $18,000",
  "output": "Risk Level: HIGH. Primary factor: debt-to-income ratio exceeds guidelines...",
  "metadata": {
    "task_type": "credit_risk_reasoning",
    "domain": "finance",
    "model_used": "gemini-1.5-flash",
    "generation_timestamp": "2026-05-22T10:00:00+00:00",
    "seed": 42,
    "example_id": "uuid-here",
    "is_synthetic": true
  }
}
```

This format is compatible with popular fine-tuning frameworks:
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
- [Axolotl](https://github.com/axolotl-ai-cloud/axolotl)
- [Unsloth](https://github.com/unslothai/unsloth)

---

## Adapting to Your Domain

To switch from finance to another domain (e.g., medical, legal, logistics):

### Step 1 — Update `templates.py`
- Replace `make_finance_scenario()` with a domain-specific scenario generator.
- Add prompt builder functions for your task types.
- Register them in `TASK_REGISTRY`.

### Step 2 — Update `schemas.py`
- Replace `FinanceInput` and `FinanceLabel` with domain-specific Pydantic models.
- Update field names and validation rules for your domain.

### Step 3 — Update `config.yaml`
- Set `domain:` to your domain name.
- Update `generation.task_weights` with your task types.

See [`docs/customization_guide.md`](docs/customization_guide.md) for detailed per-domain instructions covering medical, legal, insurance, logistics, education, and cybersecurity.

---

## Safety Notes

Generated data is **entirely synthetic**. Before using it to fine-tune a production model:

- Manually review a sample of generated records.
- Run `python qa_check.py` to check field quality and blocked terms.
- Have domain experts validate examples in high-stakes domains.
- Do not inject real patient, customer, or legal case data into prompts.
- Do not use fine-tuned models for autonomous high-stakes decisions without human oversight.

For domain-specific safety guidance, see [`docs/safety_notes.md`](docs/safety_notes.md).

---

## Pre-Commit Safety Scan

Before committing, run:

```bash
python scripts/sanitize_scan.py
```

This scans for:
- API keys and secrets
- Private key blocks
- Database connection strings
- JWT tokens
- Internal path references

---

## Disclaimer

All generated examples are synthetic and do not represent real individuals, real accounts, or real decisions. This toolkit is provided for research, education, and simulation purposes. Generated data should be reviewed by qualified domain experts before being used to train models intended for real-world deployment. The authors assume no liability for decisions made by models trained with this toolkit.

---

## License

[MIT License](LICENSE)
