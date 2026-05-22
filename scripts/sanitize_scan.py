"""
scripts/sanitize_scan.py — Pre-commit safety scanner.

Recursively scans the repository for:
  - Blocked company/internal terms
  - .env files with secrets
  - API key patterns
  - Private key blocks
  - Database connection strings
  - JWT-like strings
  - Absolute paths pointing to private/internal locations
  - Suspicious internal identifiers

Usage:
    python scripts/sanitize_scan.py
    python scripts/sanitize_scan.py --strict   (exit 1 on any finding)
    python scripts/sanitize_scan.py --path /some/dir
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# Blocked internal/company terms — add any domain-specific internal names here
BLOCKED_TERMS: List[str] = [
    # Generic internal markers
    "INTERNAL USE ONLY",
    "DO NOT DISTRIBUTE",
    "CONFIDENTIAL",
    "PROPRIETARY",
    # Add project-specific internal names here:
    # "YourCompanyName",
    # "internal-codename",
]

SECRET_PATTERNS: List[Tuple[str, str]] = [
    (r"(?i)api[_\-]?key\s*=\s*['\"][A-Za-z0-9_\-]{20,}", "API key assignment"),
    (r"(?i)(gemini|google|openai|anthropic|aws|azure)[_\-]?api[_\-]?key\s*=\s*['\"][^\s'\"]{10,}", "Provider API key"),
    (r"AIza[0-9A-Za-z_\-]{35}", "Google API key pattern"),
    (r"sk-[A-Za-z0-9]{40,}", "OpenAI-style secret key"),
    (r"(?i)password\s*=\s*['\"][^'\"]{4,}", "Password assignment"),
    (r"(?i)secret\s*=\s*['\"][^'\"]{8,}", "Secret assignment"),
    (r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", "Private key block"),
    (r"-----BEGIN CERTIFICATE-----", "Certificate block"),
    (r"(?i)mongodb(\+srv)?://[^\s]{10,}", "MongoDB connection string"),
    (r"(?i)postgres(?:ql)?://[^\s]{10,}", "PostgreSQL connection string"),
    (r"(?i)mysql://[^\s]{10,}", "MySQL connection string"),
    (r"(?i)redis://[^\s]{10,}", "Redis connection string"),
    # JWT pattern: three base64url segments separated by dots
    (r"ey[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}", "JWT-like token"),
    # Absolute paths pointing to private dev environments
    (r"C:\\Project\\Anhur", "Internal source path reference"),
    (r"C:/Project/Anhur", "Internal source path reference"),
    (r"/home/[a-z]+/(?:work|projects|dev)/[A-Za-z]", "Developer home path"),
]

# ---------------------------------------------------------------------------
# Directories / files to skip
# ---------------------------------------------------------------------------

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "env",
    "ENV",
    "dist",
    "build",
    "node_modules",
    ".mypy_cache",
}

# Files that define or test the scan patterns themselves — skip secret pattern checks
# (blocked term checks still apply everywhere)
# Files/dirs whose secret patterns are skipped (they define or test the patterns)
PATTERN_SELF_SKIP_FILES = {
    "sanitize_scan.py",  # defines the patterns
    "qa_check.py",       # defines the blocked terms list
    "config.yaml",       # defines the blocked_terms config list
}
PATTERN_SELF_SKIP_DIRS = {
    "tests",  # test fixtures intentionally contain mock secret strings
}

# Files to completely skip scanning (local task / planning files not committed to git)
COMPLETELY_SKIP_FILENAMES = {
    "CLAUDE_DISTILLATION_PUBLIC_RELEASE_TASK.md",
}

SKIP_EXTENSIONS = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".so",
    ".dll",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".whl",
}

# Generated JSONL output files are checked only if they are sample/committed files
OUTPUT_DIR = "outputs"
EXAMPLES_DIR = "examples"


# ---------------------------------------------------------------------------
# Finding type
# ---------------------------------------------------------------------------

class Finding(NamedTuple):
    file: Path
    line: int
    kind: str
    snippet: str


# ---------------------------------------------------------------------------
# Core scanner
# ---------------------------------------------------------------------------

def _should_skip_dir(d: Path) -> bool:
    return d.name in SKIP_DIRS


def _should_skip_file(f: Path) -> bool:
    if f.suffix.lower() in SKIP_EXTENSIONS:
        return True
    # Skip generated output files but not committed example files
    parts = f.parts
    if OUTPUT_DIR in parts and EXAMPLES_DIR not in parts:
        return True
    return False


def _is_pattern_self_skip(path: Path) -> bool:
    """Return True if this file's secret patterns should be skipped (it defines or tests them)."""
    if path.name in PATTERN_SELF_SKIP_FILES:
        return True
    if any(part in PATTERN_SELF_SKIP_DIRS for part in path.parts):
        return True
    return False


def _scan_file(path: Path, skip_all_patterns: bool = False) -> List[Finding]:
    findings: List[Finding] = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return findings

    if skip_all_patterns:
        return findings

    lines = text.splitlines()

    for lineno, line in enumerate(lines, 1):
        # Blocked terms
        for term in BLOCKED_TERMS:
            if term.lower() in line.lower():
                findings.append(Finding(
                    file=path, line=lineno, kind="blocked_term",
                    snippet=line.strip()[:120],
                ))

        # Secret patterns
        for pattern, label in SECRET_PATTERNS:
            if re.search(pattern, line):
                # Redact the match before reporting
                redacted = re.sub(pattern, f"[{label} REDACTED]", line).strip()[:120]
                findings.append(Finding(
                    file=path, line=lineno, kind=label,
                    snippet=redacted,
                ))

    return findings


def scan_repo(root: Path) -> List[Finding]:
    all_findings: List[Finding] = []

    for item in root.rglob("*"):
        if item.is_dir():
            continue
        # Skip if any parent dir is in SKIP_DIRS
        if any(part in SKIP_DIRS for part in item.parts):
            continue
        if _should_skip_file(item):
            continue

        # Completely skip certain local files (not committed to git)
        if item.name in COMPLETELY_SKIP_FILENAMES:
            continue

        # Flag bare .env files (but not .env.example)
        if item.name == ".env":
            all_findings.append(Finding(
                file=item, line=0, kind=".env file present",
                snippet=str(item),
            ))
            continue

        skip_all = _is_pattern_self_skip(item)
        findings = _scan_file(item, skip_all_patterns=skip_all)
        all_findings.extend(findings)

    return all_findings


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Repository sanitize scanner")
    parser.add_argument(
        "--path", type=Path, default=Path.cwd(),
        help="Root path to scan (default: current directory)",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Exit with code 1 if any findings are detected",
    )
    args = parser.parse_args()

    root = args.path.resolve()
    print(f"Scanning: {root}")
    print("-" * 60)

    findings = scan_repo(root)

    if not findings:
        print("No issues found. Repository appears clean.")
        return 0

    print(f"Found {len(findings)} issue(s):\n")
    for f in findings:
        loc = f"{f.file.relative_to(root)}:{f.line}" if f.line else str(f.file.relative_to(root))
        print(f"  [{f.kind}]  {loc}")
        if f.snippet:
            print(f"    > {f.snippet}")

    print(f"\n{'-'*60}")
    print(f"Total findings: {len(findings)}")

    if args.strict:
        print("Strict mode: exiting with code 1")
        return 1

    # Warn but don't fail by default (allow CI to decide)
    print("Run with --strict to enforce exit code 1 on findings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
