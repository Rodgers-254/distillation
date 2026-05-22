"""
generate_gemini_distill.py — Gemini-powered synthetic data distillation engine.

Usage:
    python generate_gemini_distill.py

Environment variables (set in .env for local development, never commit .env):
    GEMINI_API_KEY   — your Google AI API key
    GOOGLE_API_KEY   — alternative key name (checked as fallback)

This script:
  1. Loads config.yaml
  2. Picks task types from templates.py by configured weights
  3. Calls the Gemini API to generate synthetic fine-tuning examples
  4. Validates every record against schemas.py
  5. Writes valid records to outputs/train.jsonl and outputs/eval.jsonl

Customize templates.py and schemas.py for your target domain.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("distill")

# ---------------------------------------------------------------------------
# Imports from local modules
# ---------------------------------------------------------------------------

from schemas import (
    DistillationMetadata,
    GenerationBatch,
    SyntheticExample,
    TaskType,
)
from templates import TASK_REGISTRY, get_prompt_for_task

# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# API key resolution
# ---------------------------------------------------------------------------

def get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise EnvironmentError(
            "No API key found. Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment "
            "or in a local .env file (do NOT commit .env)."
        )
    return key


# ---------------------------------------------------------------------------
# Gemini client setup
# ---------------------------------------------------------------------------

def make_gemini_client(api_key: str):
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        return genai
    except ImportError:
        raise ImportError(
            "google-generativeai is not installed. Run: pip install google-generativeai"
        )


# ---------------------------------------------------------------------------
# Rate limiting helpers
# ---------------------------------------------------------------------------

_last_request_time: float = 0.0


def _throttle(min_gap_seconds: float) -> None:
    global _last_request_time
    now = time.monotonic()
    elapsed = now - _last_request_time
    if elapsed < min_gap_seconds:
        time.sleep(min_gap_seconds - elapsed)
    _last_request_time = time.monotonic()


def _backoff_sleep(attempt: int, base: float = 2.0, jitter: float = 0.5) -> None:
    delay = base ** attempt + random.uniform(0, jitter)
    log.warning("Backing off for %.1f s (attempt %d)", delay, attempt)
    time.sleep(delay)


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "quota" in msg or "rate" in msg or "resource exhausted" in msg


# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> Optional[Dict]:
    """Extract the first JSON object from a text response."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None


def _validate_example_dict(data: Dict, min_len: int, max_len: int) -> Optional[str]:
    """Return an error string or None if valid."""
    if not isinstance(data, dict):
        return "not a dict"
    for field in ("instruction", "output"):
        val = data.get(field, "")
        if not isinstance(val, str) or len(val.strip()) < min_len:
            return f"field '{field}' is too short or missing"
        if len(val) > max_len:
            return f"field '{field}' exceeds max length"
    return None


# ---------------------------------------------------------------------------
# Task weight distribution
# ---------------------------------------------------------------------------

def _build_weighted_task_list(task_weights: Dict[str, float], total: int) -> List[str]:
    """Build a shuffled list of task types proportional to their weights."""
    tasks: List[str] = []
    for task, weight in task_weights.items():
        if task not in TASK_REGISTRY:
            log.warning("Task '%s' not found in TASK_REGISTRY — skipping", task)
            continue
        count = max(1, round(weight * total))
        tasks.extend([task] * count)
    random.shuffle(tasks)
    return tasks


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_one_example(
    genai,
    task_type: str,
    model_name: str,
    temperature: float,
    max_output_tokens: int,
    min_len: int,
    max_len: int,
    max_retries: int,
    sleep_gap: float,
) -> Optional[Dict]:
    """
    Call Gemini for one synthetic example. Returns a raw dict or None on failure.
    """
    for attempt in range(max_retries):
        try:
            system_prompt, user_prompt = get_prompt_for_task(task_type)
            _throttle(sleep_gap)

            model = genai.GenerativeModel(
                model_name=model_name,
                system_instruction=system_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            )
            response = model.generate_content(
                f"{user_prompt}\n\n"
                "Respond ONLY with a JSON object with keys: "
                "\"instruction\", \"input\", \"output\". "
                "No markdown, no explanation, just the JSON object."
            )

            raw_text = response.text.strip()
            data = _extract_json(raw_text)
            if data is None:
                log.debug("Could not parse JSON from response: %.120s", raw_text)
                continue

            data.setdefault("input", "")
            error = _validate_example_dict(data, min_len, max_len)
            if error:
                log.debug("Validation failed (%s): %.80s", error, str(data))
                continue

            return data

        except Exception as exc:
            if _is_rate_limit_error(exc):
                _backoff_sleep(attempt)
            else:
                log.warning("Generation error (attempt %d): %s", attempt + 1, exc)
                if attempt < max_retries - 1:
                    time.sleep(1.0)

    return None


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def _open_output_files(cfg: Dict) -> Tuple:
    out_dir = Path(cfg["output"]["directory"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = Path(cfg["output"]["train_file"])
    eval_path = Path(cfg["output"]["eval_file"])
    train_file = open(train_path, "w", encoding="utf-8")
    eval_file = open(eval_path, "w", encoding="utf-8")
    log.info("Writing train → %s", train_path)
    log.info("Writing eval  → %s", eval_path)
    return train_file, eval_file, train_path, eval_path


def _write_example(
    fh,
    raw: Dict,
    task_type: str,
    model_name: str,
    seed: int,
) -> None:
    record = SyntheticExample(
        instruction=raw["instruction"],
        input=raw.get("input", ""),
        output=raw["output"],
        metadata=DistillationMetadata(
            task_type=TaskType(task_type),
            domain="finance",
            model_used=model_name,
            generation_timestamp=datetime.now(timezone.utc).isoformat(),
            seed=seed,
            example_id=str(uuid.uuid4()),
            is_synthetic=True,
        ),
    )
    fh.write(record.to_jsonl_line() + "\n")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = load_config()

    seed = cfg["generation"].get("seed", 42)
    random.seed(seed)

    api_key = get_api_key()
    genai = make_gemini_client(api_key)

    model_name: str = cfg["gemini"]["model"]
    temperature: float = float(cfg["gemini"]["temperature"])
    max_output_tokens: int = int(cfg["gemini"]["max_output_tokens"])
    total_examples: int = int(cfg["generation"]["total_examples"])
    eval_fraction: float = float(cfg["generation"]["eval_fraction"])
    max_retries: int = int(cfg["generation"]["max_retries"])
    sleep_gap: float = float(cfg["rate_limit"]["sleep_between_batches"])
    min_len: int = int(cfg["quality"]["min_output_length"])
    max_len: int = int(cfg["quality"]["max_output_length"])
    task_weights: Dict[str, float] = cfg["generation"]["task_weights"]

    eval_target = max(1, math.floor(total_examples * eval_fraction))
    train_target = total_examples - eval_target

    log.info("=== Distillation starting ===")
    log.info("Model      : %s", model_name)
    log.info("Domain     : %s", cfg.get("domain", "finance"))
    log.info("Train/Eval : %d / %d", train_target, eval_target)
    log.info("Tasks      : %s", list(task_weights.keys()))

    task_queue = _build_weighted_task_list(task_weights, total_examples)

    train_file, eval_file, train_path, eval_path = _open_output_files(cfg)

    train_count = 0
    eval_count = 0
    rejected = 0
    task_idx = 0
    seen_hashes: set = set()

    try:
        while train_count < train_target or eval_count < eval_target:
            task_type = task_queue[task_idx % len(task_queue)]
            task_idx += 1

            raw = generate_one_example(
                genai=genai,
                task_type=task_type,
                model_name=model_name,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                min_len=min_len,
                max_len=max_len,
                max_retries=max_retries,
                sleep_gap=sleep_gap,
            )

            if raw is None:
                rejected += 1
                log.warning("Rejected example #%d for task '%s'", rejected, task_type)
                if rejected > total_examples * 2:
                    log.error("Too many rejections — aborting. Check your API key and config.")
                    break
                continue

            # Deduplication
            fingerprint = hash(raw["instruction"][:80] + raw["output"][:80])
            if fingerprint in seen_hashes:
                log.debug("Duplicate detected — skipping")
                continue
            seen_hashes.add(fingerprint)

            # Route to train or eval
            if eval_count < eval_target:
                _write_example(eval_file, raw, task_type, model_name, seed)
                eval_count += 1
                total_done = train_count + eval_count
                log.info("[%d/%d] eval  | task=%s", total_done, total_examples, task_type)
            elif train_count < train_target:
                _write_example(train_file, raw, task_type, model_name, seed)
                train_count += 1
                total_done = train_count + eval_count
                log.info("[%d/%d] train | task=%s", total_done, total_examples, task_type)
            else:
                break

    finally:
        train_file.close()
        eval_file.close()

    log.info("=== Distillation complete ===")
    log.info("Train examples : %d  →  %s", train_count, train_path)
    log.info("Eval examples  : %d  →  %s", eval_count, eval_path)
    log.info("Rejected       : %d", rejected)
    log.info("Run `python qa_check.py` to validate outputs.")


if __name__ == "__main__":
    main()
