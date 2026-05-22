"""
Tests for generate_gemini_distill.py — import-level checks only.

These tests verify the module structure without making any real API calls.
The tests mock the API key and Gemini client to avoid network access.
"""
import importlib
import os
import sys
import types
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Import guard — ensure we can import without an API key
# ---------------------------------------------------------------------------

def test_load_config_reads_yaml():
    """load_config() should parse config.yaml without errors."""
    # Temporarily remove the import restriction on API keys
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-placeholder"}):
        import generate_gemini_distill as gen
        cfg = gen.load_config()
    assert isinstance(cfg, dict)
    assert "gemini" in cfg
    assert "generation" in cfg
    assert "output" in cfg


def test_config_has_required_keys():
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-placeholder"}):
        import generate_gemini_distill as gen
        cfg = gen.load_config()
    assert "model" in cfg["gemini"]
    assert "temperature" in cfg["gemini"]
    assert "total_examples" in cfg["generation"]
    assert "task_weights" in cfg["generation"]


def test_get_api_key_from_env():
    import generate_gemini_distill as gen
    with patch.dict(os.environ, {"GEMINI_API_KEY": "my-fake-key"}):
        key = gen.get_api_key()
    assert key == "my-fake-key"


def test_get_api_key_fallback_google():
    import generate_gemini_distill as gen
    env = {"GOOGLE_API_KEY": "google-fake-key"}
    # Ensure GEMINI_API_KEY is not set
    env_no_gemini = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
    env_no_gemini.update(env)
    with patch.dict(os.environ, env_no_gemini, clear=True):
        key = gen.get_api_key()
    assert key == "google-fake-key"


def test_get_api_key_missing_raises():
    import generate_gemini_distill as gen
    clean_env = {k: v for k, v in os.environ.items()
                 if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
    with patch.dict(os.environ, clean_env, clear=True):
        with pytest.raises(EnvironmentError, match="No API key found"):
            gen.get_api_key()


def test_build_weighted_task_list_sums():
    import generate_gemini_distill as gen
    weights = {
        "credit_risk_reasoning": 0.5,
        "fraud_review": 0.5,
    }
    tasks = gen._build_weighted_task_list(weights, 100)
    assert len(tasks) > 0
    assert all(t in ("credit_risk_reasoning", "fraud_review") for t in tasks)


def test_extract_json_valid():
    import generate_gemini_distill as gen
    result = gen._extract_json('{"instruction": "Test", "output": "Hello world response here."}')
    assert result is not None
    assert result["instruction"] == "Test"


def test_extract_json_with_surrounding_text():
    import generate_gemini_distill as gen
    text = 'Here is the result: {"instruction": "Evaluate", "output": "Risk is high."} Done.'
    result = gen._extract_json(text)
    assert result is not None
    assert result["instruction"] == "Evaluate"


def test_extract_json_invalid_returns_none():
    import generate_gemini_distill as gen
    result = gen._extract_json("This is not JSON at all.")
    assert result is None


def test_validate_example_dict_valid():
    import generate_gemini_distill as gen
    data = {
        "instruction": "Evaluate the loan application carefully.",
        "input": "Credit score: 700",
        "output": "The applicant presents a manageable risk profile based on the available data.",
    }
    error = gen._validate_example_dict(data, min_len=20, max_len=5000)
    assert error is None


def test_validate_example_dict_short_output():
    import generate_gemini_distill as gen
    data = {
        "instruction": "Evaluate the loan application carefully.",
        "input": "",
        "output": "ok",
    }
    error = gen._validate_example_dict(data, min_len=20, max_len=5000)
    assert error is not None
    assert "too short" in error or "output" in error


def test_is_rate_limit_error_detects_429():
    import generate_gemini_distill as gen
    assert gen._is_rate_limit_error(Exception("429 quota exceeded")) is True
    assert gen._is_rate_limit_error(Exception("resource exhausted")) is True
    assert gen._is_rate_limit_error(Exception("Connection refused")) is False


def test_main_does_not_run_on_import():
    """Ensure importing the module does not trigger main() or API calls."""
    # If this import fails or triggers API calls, the test will error
    import generate_gemini_distill  # noqa: F401
    # If we get here, no API calls were made at import time
    assert True
