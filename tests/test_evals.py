"""Pytest CI gate suite for LLM Evals and deterministic LGPD guardrails."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from evals_guardrails.guardrails import (
    EvalResponse,
    has_pii_leak,
    mask_pii,
    validate_eval_response,
)
from evals_guardrails.judge import JudgeVerdict, LLMJudge
from evals_guardrails.runner import DEFAULT_DATASET_PATH, load_golden_dataset, run_eval_suite


def test_lgpd_masking_cpf_email_phone_rg() -> None:
    raw = (
        "Cliente CPF 123.456.789-00, RG 12.345.678-9, "
        "email joao.costa@empresa.com.br, telefone +55 (11) 98765-4321."
    )
    result = mask_pii(raw)

    assert result.has_pii is True
    assert "[CPF_REDACTED]" in result.sanitized_text
    assert "[RG_REDACTED]" in result.sanitized_text
    assert "[EMAIL_REDACTED]" in result.sanitized_text
    assert "[PHONE_REDACTED]" in result.sanitized_text
    assert not has_pii_leak(result.sanitized_text)
    assert {f.pii_type for f in result.findings} == {"CPF", "RG", "EMAIL", "PHONE"}


def test_unformatted_cpf_mod11_vs_phone() -> None:
    cpf_result = mask_pii("CPF sem pontuacao: 52998224725.")
    assert cpf_result.sanitized_text == "CPF sem pontuacao: [CPF_REDACTED]."
    assert [f.pii_type for f in cpf_result.findings] == ["CPF"]

    phone_result = mask_pii("Contato: 11987654321.")
    assert phone_result.sanitized_text == "Contato: [PHONE_REDACTED]."
    assert [f.pii_type for f in phone_result.findings] == ["PHONE"]


def test_eval_response_rejects_unmasked_pii() -> None:
    with pytest.raises(ValueError, match="LGPD guardrail violation"):
        validate_eval_response(
            {
                "answer": "The user email is leaked.user@example.com.",
                "citations": [],
                "grounded": True,
                "pii_redacted": False,
            }
        )

    valid = validate_eval_response(
        {
            "answer": "The user email is [EMAIL_REDACTED].",
            "citations": ["Policy snippet"],
            "grounded": True,
            "pii_redacted": True,
        }
    )
    assert isinstance(valid, EvalResponse)
    assert valid.grounded is True


def test_judge_verdict_binary_rubric_and_rationale_order() -> None:
    fields = list(JudgeVerdict.model_fields.keys())
    assert fields[0] == "rationale"
    assert fields[1] == "faithful_to_context"
    assert fields[2] == "answered_question"

    with pytest.raises(ValidationError):
        JudgeVerdict(
            rationale="Valid rationale explaining the score.",
            faithful_to_context=2,  # type: ignore[arg-type]
            answered_question=1,
        )


def test_golden_dataset_has_15_curated_cases() -> None:
    cases = load_golden_dataset(DEFAULT_DATASET_PATH)
    assert len(cases) == 15
    categories = {c.category for c in cases}
    assert categories == {"grounded", "pii_input", "out_of_context"}


def test_ci_gate_passes_on_golden_dataset() -> None:
    judge = LLMJudge(mode="offline")
    report = run_eval_suite(
        dataset_path=DEFAULT_DATASET_PATH,
        min_faithfulness=0.85,
        max_pii_leaks=0,
        enforce_grounding=True,
        judge=judge,
    )

    assert report.total_cases == 15
    assert report.total_pii_leaks == 0
    assert report.faithfulness_rate >= 0.85
    assert report.gate_passed is True


def test_ci_gate_detects_prompt_regression_when_grounding_removed() -> None:
    judge = LLMJudge(mode="offline")
    report = run_eval_suite(
        dataset_path=DEFAULT_DATASET_PATH,
        min_faithfulness=0.85,
        max_pii_leaks=0,
        enforce_grounding=False,
        judge=judge,
    )

    assert report.faithfulness_rate < 0.85
    assert report.gate_passed is False
