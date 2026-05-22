"""
qa_check.py — Lightweight validation utility for generated JSONL outputs.

Usage:
    python qa_check.py
    python qa_check.py --file outputs/train.jsonl

Checks each record for:
  - Required fields (instruction, output)
  - Field length constraints from config.yaml
  - Empty or whitespace-only fields
  - Blocked/internal terms
  - Duplicate detection
  - Pydantic schema compliance

Prints a pass/fail summary at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from schemas import QAResult, SyntheticExample

CONFIG_PATH = Path(__file__).parent / "config.yaml"

# Default blocked term patterns (case-insensitive)
_DEFAULT_BLOCKED = [
    "CONFIDENTIAL",
    "INTERNAL USE ONLY",
    "DO NOT DISTRIBUTE",
    "SECRET",
    "API_KEY",
    "PRIVATE KEY",
    "password",
    "BEGIN RSA",
    "BEGIN EC",
]


def _load_config() -> Dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _read_jsonl(path: Path) -> List[Dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  [WARN] Line {lineno}: invalid JSON — {e}")
    return records


def _fingerprint(record: Dict) -> str:
    text = (record.get("instruction", "") + record.get("output", ""))[:160]
    return hashlib.sha256(text.encode()).hexdigest()


def _check_blocked_terms(text: str, blocked: List[str]) -> Optional[str]:
    lower = text.lower()
    for term in blocked:
        if term.lower() in lower:
            return term
    return None


def _validate_record(
    record: Dict,
    blocked_terms: List[str],
    min_len: int,
    max_len: int,
) -> Tuple[bool, List[str]]:
    """Return (is_valid, list_of_failure_reasons)."""
    failures = []

    # Required fields
    for field in ("instruction", "output"):
        val = record.get(field, None)
        if val is None:
            failures.append(f"missing field '{field}'")
        elif not isinstance(val, str) or not val.strip():
            failures.append(f"empty field '{field}'")
        elif len(val.strip()) < min_len:
            failures.append(f"field '{field}' too short ({len(val.strip())} < {min_len})")
        elif len(val) > max_len:
            failures.append(f"field '{field}' too long ({len(val)} > {max_len})")

    # Blocked terms check across all string fields
    combined = " ".join(str(v) for v in record.values() if isinstance(v, str))
    hit = _check_blocked_terms(combined, blocked_terms)
    if hit:
        failures.append(f"blocked term found: '{hit}'")

    # Pydantic schema check (if metadata present)
    if "metadata" in record:
        try:
            SyntheticExample(**record)
        except Exception as e:
            failures.append(f"schema validation error: {e}")

    return len(failures) == 0, failures


def check_file(path: Path) -> QAResult:
    cfg = _load_config()
    min_len = cfg.get("quality", {}).get("min_output_length", 20)
    max_len = cfg.get("quality", {}).get("max_output_length", 4000)
    blocked_terms = cfg.get("blocked_terms", []) + _DEFAULT_BLOCKED

    print(f"\n{'-'*60}")
    print(f"  QA Check: {path}")
    print(f"{'-'*60}")

    if not path.exists():
        print(f"  [ERROR] File not found: {path}")
        return QAResult(
            total_examples=0, valid_count=0, invalid_count=0,
            empty_field_count=0, blocked_term_count=0, duplicate_count=0,
            pass_rate=0.0, failures=[f"File not found: {path}"],
        )

    records = _read_jsonl(path)
    total = len(records)
    if total == 0:
        print("  [WARN] No records found in file.")
        return QAResult(
            total_examples=0, valid_count=0, invalid_count=0,
            empty_field_count=0, blocked_term_count=0, duplicate_count=0,
            pass_rate=0.0, failures=["No records found"],
        )

    seen_hashes: set = set()
    valid_count = 0
    invalid_count = 0
    empty_field_count = 0
    blocked_term_count = 0
    duplicate_count = 0
    all_failures: List[str] = []

    for i, record in enumerate(records, 1):
        # Duplicate detection
        fp = _fingerprint(record)
        if fp in seen_hashes:
            duplicate_count += 1
            all_failures.append(f"record {i}: duplicate")
            invalid_count += 1
            continue
        seen_hashes.add(fp)

        is_valid, reasons = _validate_record(record, blocked_terms, min_len, max_len)

        for reason in reasons:
            if "empty" in reason or "missing" in reason:
                empty_field_count += 1
            if "blocked" in reason:
                blocked_term_count += 1
            all_failures.append(f"record {i}: {reason}")

        if is_valid:
            valid_count += 1
        else:
            invalid_count += 1

    pass_rate = valid_count / total if total > 0 else 0.0

    print(f"  Total records   : {total}")
    print(f"  Valid           : {valid_count}  ({pass_rate:.0%})")
    print(f"  Invalid         : {invalid_count}")
    print(f"  Duplicates      : {duplicate_count}")
    print(f"  Empty fields    : {empty_field_count}")
    print(f"  Blocked terms   : {blocked_term_count}")

    if all_failures[:10]:
        print(f"\n  First failures:")
        for f in all_failures[:10]:
            print(f"    • {f}")
        if len(all_failures) > 10:
            print(f"    ... and {len(all_failures) - 10} more")

    status = "PASS" if pass_rate >= 0.8 else "FAIL"
    print(f"\n  Result: {status} (pass rate {pass_rate:.0%})")
    print()

    return QAResult(
        total_examples=total,
        valid_count=valid_count,
        invalid_count=invalid_count,
        empty_field_count=empty_field_count,
        blocked_term_count=blocked_term_count,
        duplicate_count=duplicate_count,
        pass_rate=pass_rate,
        failures=all_failures,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="QA check for distillation outputs")
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Path to a specific JSONL file to check (default: checks train + eval from config)",
    )
    args = parser.parse_args()

    cfg = _load_config()
    if args.file:
        files_to_check = [args.file]
    else:
        files_to_check = [
            Path(cfg.get("output", {}).get("train_file", "outputs/train.jsonl")),
            Path(cfg.get("output", {}).get("eval_file", "outputs/eval.jsonl")),
        ]

    print("=== QA Check ===")
    results = [check_file(f) for f in files_to_check]

    overall_pass = all(r.passed for r in results if r.total_examples > 0)
    print("=== Overall:", "PASS" if overall_pass else "FAIL", "===")

    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
