"""Tests for scripts/sanitize_scan.py"""
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from sanitize_scan import _scan_file, scan_repo, Finding


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _write_temp(content: str, suffix: str = ".py") -> Path:
    tmp = tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix, mode="w", encoding="utf-8"
    )
    tmp.write(content)
    tmp.close()
    return Path(tmp.name)


# ---------------------------------------------------------------------------
# _scan_file tests
# ---------------------------------------------------------------------------

def test_scan_clean_file():
    p = _write_temp("# This is a clean Python file\nresult = 42\n")
    findings = _scan_file(p)
    assert findings == []
    p.unlink()


def test_scan_detects_google_api_key():
    p = _write_temp('GEMINI_API_KEY = "AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ12345678"\n')
    findings = _scan_file(p)
    assert len(findings) >= 1
    kinds = [f.kind for f in findings]
    assert any("API key" in k or "Google" in k or "key" in k.lower() for k in kinds)
    p.unlink()


def test_scan_detects_private_key_block():
    p = _write_temp("-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAK...\n-----END RSA PRIVATE KEY-----\n")
    findings = _scan_file(p)
    assert len(findings) >= 1
    assert any("Private key" in f.kind or "private" in f.kind.lower() for f in findings)
    p.unlink()


def test_scan_detects_postgres_url():
    p = _write_temp('DB_URL = "postgresql://admin:secret@prod-db.example.com:5432/mydb"\n')
    findings = _scan_file(p)
    assert len(findings) >= 1
    assert any("ostgre" in f.kind for f in findings)
    p.unlink()


def test_scan_detects_mongodb_url():
    p = _write_temp('MONGO_URI = "mongodb+srv://user:pass@cluster.mongodb.net/mydb"\n')
    findings = _scan_file(p)
    assert len(findings) >= 1
    assert any("ongo" in f.kind for f in findings)
    p.unlink()


def test_scan_detects_internal_path():
    p = _write_temp("# Copied from C:\\Project\\Anhur\\internal_module.py\n")
    findings = _scan_file(p)
    assert len(findings) >= 1
    assert any("Internal" in f.kind or "path" in f.kind.lower() for f in findings)
    p.unlink()


def test_scan_detects_blocked_term_confidential():
    p = _write_temp("# INTERNAL USE ONLY — do not share this file\n")
    findings = _scan_file(p)
    assert len(findings) >= 1
    assert any("blocked_term" in f.kind for f in findings)
    p.unlink()


def test_scan_detects_openai_key():
    p = _write_temp('key = "sk-ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwx"\n')
    findings = _scan_file(p)
    assert len(findings) >= 1
    p.unlink()


# ---------------------------------------------------------------------------
# scan_repo tests
# ---------------------------------------------------------------------------

def test_scan_repo_clean_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "clean.py").write_text("result = 1 + 1\n", encoding="utf-8")
        findings = scan_repo(root)
    assert findings == []


def test_scan_repo_finds_env_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / ".env").write_text("GEMINI_API_KEY=realkey123\n", encoding="utf-8")
        findings = scan_repo(root)
    assert any(".env" in f.kind for f in findings)


def test_scan_repo_skips_pycache():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        pycache = root / "__pycache__"
        pycache.mkdir()
        (pycache / "secret.py").write_text(
            'GEMINI_API_KEY = "AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ12345"\n',
            encoding="utf-8",
        )
        findings = scan_repo(root)
    # Should NOT find the file inside __pycache__
    assert all("__pycache__" not in str(f.file) for f in findings)


def test_scan_repo_skips_venv():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        venv = root / ".venv"
        venv.mkdir()
        (venv / "secret.py").write_text(
            'PASSWORD = "supersecret123"\n',
            encoding="utf-8",
        )
        findings = scan_repo(root)
    assert all(".venv" not in str(f.file) for f in findings)
