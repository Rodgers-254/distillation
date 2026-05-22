# Safety Notes

This document provides practical guidance for responsible use of synthetic data distillation in high-stakes domains.

---

## General Principles

### 1. All Generated Data Is Synthetic
Every record produced by this toolkit is entirely artificial. Scenarios, applicant IDs, patient demographics, case facts, and transaction data are randomly generated and do not represent real people, real accounts, or real events.

**You must maintain this property.** Do not inject real customer data, real patient records, real legal cases, or real transaction logs into the prompt templates as a "seed." This would compromise the synthetic nature of the output and may violate privacy regulations.

### 2. Review Before Fine-Tuning
AI models trained on synthetic data can inherit errors, biases, or hallucinations present in the generated dataset. Before using any JSONL output to fine-tune a production model:

- Manually sample at least 5–10% of the generated examples.
- Run `python qa_check.py` to check pass rates and field quality.
- Have a domain expert review examples for factual accuracy and tone.
- Remove any records that contain incorrect, harmful, or misleading content.

### 3. No Secrets or PII in Prompts
Never include real personal information in prompt templates or config files:
- No real names, phone numbers, or addresses
- No real email addresses or usernames
- No customer IDs from production systems
- No API keys, passwords, or credentials

Use the `scripts/sanitize_scan.py` scanner to catch accidental leaks before committing.

---

## Domain-Specific Guidance

### Finance
- Generated credit risk assessments and adverse action letters are for **training AI assistants** — they are not legally binding decisions and should not be used as such.
- Do not train a model to make final credit decisions autonomously without human oversight and regulatory compliance review.
- Ensure your use of AI in lending decisions complies with relevant regulations (e.g., Equal Credit Opportunity Act, Fair Credit Reporting Act, EU AI Act).
- Simulated DTI thresholds, credit score cutoffs, and risk levels in templates are illustrative only and do not reflect any regulatory or institutional standard.

### Medical / Clinical
- Synthetic clinical scenarios are for **educational and simulation purposes only**.
- Do not use models fine-tuned on this data to make real patient care decisions without review by licensed clinicians.
- Generated differential diagnoses, triage assessments, and medication explanations are illustrative and may be factually incorrect.
- Clinical AI systems that influence patient safety decisions typically require regulatory clearance (FDA 510(k), CE marking, etc.) in addition to rigorous validation.
- Do not include any real patient data even pseudonymized — use entirely fictional demographics.

### Legal
- Generated legal analysis, contract summaries, and compliance assessments are not legal advice.
- Models trained on synthetic legal data may produce plausible-sounding but incorrect legal reasoning.
- Legal AI tools used in actual legal proceedings, contract review, or compliance decisions require review by qualified lawyers.
- Be aware that legal standards differ significantly across jurisdictions — synthetic training data should specify jurisdiction context clearly.

### Insurance
- Synthetic coverage determinations and claim assessments are for training and demonstration only.
- Insurance decisions have significant financial and legal implications — do not automate them without human review.
- Ensure any AI system used in claims processing complies with local insurance regulations.

### Cybersecurity
- Do not generate functional exploit code, working malware samples, or real attack infrastructure details.
- Generated security alert triage and incident response guidance is for training defensive AI assistants only.
- Security AI systems that block or quarantine real systems should not operate autonomously without human-in-the-loop validation.

---

## Safe Use Guidelines Summary

| Appropriate Uses | Inappropriate Uses |
|-----------------|-------------------|
| Training AI assistants to explain complex concepts | Autonomous high-stakes decision-making without oversight |
| Building educational simulations | Generating real patient/customer records |
| Developing QA tools that flag anomalies | Replacing licensed professional judgment |
| Research and benchmarking | Committing real credentials or sensitive data |
| Prototyping domain-specific chatbots | Production use without expert validation |

---

## Data Governance Recommendations

1. **Version your datasets**: Tag generated JSONL files with the model, date, seed, and config version used to produce them.
2. **Track rejections**: Monitor the rejection rate during generation. High rejection rates indicate prompt quality issues.
3. **Audit generated content**: Establish a review process before any generated dataset is used in model training.
4. **Restrict outputs**: Generated JSONL files in `outputs/` are excluded from git by `.gitignore`. Do not commit generated datasets to public repositories without review.
5. **Document limitations**: When sharing fine-tuned models derived from synthetic data, document the data source and its synthetic nature clearly.

---

## Disclaimer

The synthetic data generated by this toolkit is provided for research, education, and simulation purposes. It does not constitute professional advice in any domain (financial, medical, legal, or otherwise). The authors and contributors assume no responsibility for decisions made based on models trained with this toolkit.
