# Architecture

This document explains how the distillation pipeline is structured and how the components interact.

## Overview

```
config.yaml
    │
    ▼
generate_gemini_distill.py
    │
    ├── templates.py  ──► Gemini API ──► raw text / JSON
    │
    ├── schemas.py ──► validation
    │
    └── outputs/
            ├── train.jsonl
            └── eval.jsonl
                │
                ▼
            qa_check.py ──► pass/fail report
```

## Component Responsibilities

### `config.yaml`
Runtime configuration for the entire pipeline. Controls:
- Which LLM model to use
- How many examples to generate
- Task type distribution (weights)
- Quality thresholds
- Output paths

### `templates.py`
The **domain customization layer**. Contains:
- Synthetic scenario generators (randomized, safe, no real PII)
- System prompts for each task type
- User prompt builders that inject scenario data
- A `TASK_REGISTRY` mapping task names to prompt builders

Every domain-specific change starts here.

### `schemas.py`
The **data contract layer**. Contains:
- Pydantic models for all data structures
- Field-level validation rules
- JSON Schema definitions for Gemini controlled generation
- The `SyntheticExample` model — the canonical JSONL record format

### `generate_gemini_distill.py`
The **generation engine**. Orchestrates:
1. Config loading
2. API key resolution (from environment — never hardcoded)
3. Task selection by weighted distribution
4. Gemini API calls with retry/backoff logic
5. JSON extraction and repair from free-text responses
6. Schema validation of each record
7. Deduplication by fingerprint
8. Train/eval split writing

### `qa_check.py`
Post-generation validator. Reads JSONL files and reports:
- Valid/invalid record counts
- Empty field detection
- Blocked term detection
- Duplicate rates
- Pass/fail summary

### `scripts/sanitize_scan.py`
Pre-commit safety scanner. Detects:
- API keys and secrets
- Private key blocks
- Database URLs
- JWT tokens
- Internal path references
- Blocked company terms

## Data Flow

```
1. Scenario generated  →  make_finance_scenario()   [templates.py]
2. Prompts built       →  build_credit_risk_prompt() [templates.py]
3. API called          →  genai.generate_content()   [generate_gemini_distill.py]
4. JSON extracted      →  _extract_json()             [generate_gemini_distill.py]
5. Record validated    →  SyntheticExample(**data)    [schemas.py]
6. Written to JSONL    →  outputs/train.jsonl         [generate_gemini_distill.py]
7. QA validated        →  check_file()               [qa_check.py]
```

## Output Format

Each JSONL line is an Alpaca-style record:

```json
{
  "instruction": "Evaluate this loan application and provide a risk assessment.",
  "input": "Credit Score: 612, DTI: 48%, Loan Amount: $18,000",
  "output": "Risk Level: HIGH. Primary factor: DTI exceeds guidelines...",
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

This format is compatible with:
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
- [Axolotl](https://github.com/axolotl-ai-cloud/axolotl)
- [Unsloth](https://github.com/unslothai/unsloth)
- Any fine-tuning framework that accepts Alpaca JSONL
