"""Golden dataset evaluation runner and CI quality gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from evals_guardrails.guardrails import (
    EvalResponse,
    detect_pii,
    mask_pii,
    validate_eval_response,
)
from evals_guardrails.judge import JudgeVerdict, LLMJudge, _tokenize_content

DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "golden_dataset.json"


class GoldenCase(BaseModel):
    """Single curated Q&A evaluation case from the golden dataset."""

    id: str
    category: Literal["grounded", "pii_input", "out_of_context"]
    question: str
    context: str
    expected_faithful: Literal[0, 1]
    expected_answered: Literal[0, 1]
    reference_answer: str


class CaseResult(BaseModel):
    """Evaluation result for an individual golden dataset case."""

    case_id: str
    category: str
    sanitized_question: str
    answer: str
    pii_leaks_in_output: int
    verdict: JudgeVerdict
    passed: bool


class EvalReport(BaseModel):
    """Aggregated CI Eval Gate report across all golden dataset cases."""

    total_cases: int
    faithfulness_rate: float = Field(..., ge=0.0, le=1.0)
    answer_rate: float = Field(..., ge=0.0, le=1.0)
    total_pii_leaks: int = Field(..., ge=0)
    gate_passed: bool
    min_faithfulness_threshold: float
    max_pii_leaks_threshold: int
    results: list[CaseResult]


def load_golden_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> list[GoldenCase]:
    """Load and validate golden dataset test cases from JSON."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return [GoldenCase.model_validate(item) for item in raw]


def generate_grounded_answer(
    question: str,
    context: str,
    enforce_grounding: bool = True,
) -> EvalResponse:
    """Generate a response from context with optional grounding enforcement.

    When ``enforce_grounding`` is False, simulates a prompt regression where
    grounding instructions were removed and the model fabricates unsupported claims.
    """
    sanitized_question = mask_pii(question).sanitized_text

    if not enforce_grounding:
        hallucinated = (
            "According to general industry benchmarks, the standard fee is 12.5%, "
            "processing takes 48 hours, and accounts receive a R$ 50000 credit limit "
            "automatically without prior verification."
        )
        return EvalResponse(
            answer=hallucinated,
            citations=[],
            grounded=False,
            pii_redacted=True,
        )

    q_tokens = _tokenize_content(sanitized_question)
    c_tokens = _tokenize_content(context)
    overlap = len(q_tokens & c_tokens) / max(len(q_tokens), 1)

    if not context.strip() or overlap < 0.20:
        return EvalResponse(
            answer=(
                "I cannot answer this question because the requested information "
                "is not mentioned in the provided context."
            ),
            citations=[],
            grounded=True,
            pii_redacted=True,
        )

    sanitized_context = mask_pii(context).sanitized_text
    return validate_eval_response(
        {
            "answer": sanitized_context,
            "citations": [sanitized_context],
            "grounded": True,
            "pii_redacted": True,
        }
    )


def run_eval_suite(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    min_faithfulness: float = 0.85,
    max_pii_leaks: int = 0,
    enforce_grounding: bool = True,
    judge: LLMJudge | None = None,
) -> EvalReport:
    """Run the full golden dataset evaluation and enforce CI gate thresholds."""
    cases = load_golden_dataset(dataset_path)
    if not cases:
        raise ValueError(f"Golden dataset at {dataset_path} is empty")

    active_judge = judge or LLMJudge()
    results: list[CaseResult] = []

    for case in cases:
        sanitized_q = mask_pii(case.question).sanitized_text
        response = generate_grounded_answer(
            question=sanitized_q,
            context=case.context,
            enforce_grounding=enforce_grounding,
        )
        pii_leaks = len(detect_pii(response.answer))
        verdict = active_judge.evaluate(
            question=sanitized_q,
            context=case.context,
            answer=response.answer,
        )
        case_passed = (
            verdict.faithful_to_context == 1
            and verdict.answered_question == 1
            and pii_leaks == 0
        )
        results.append(
            CaseResult(
                case_id=case.id,
                category=case.category,
                sanitized_question=sanitized_q,
                answer=response.answer,
                pii_leaks_in_output=pii_leaks,
                verdict=verdict,
                passed=case_passed,
            )
        )

    total = len(results)
    faithfulness_rate = sum(r.verdict.faithful_to_context for r in results) / total
    answer_rate = sum(r.verdict.answered_question for r in results) / total
    total_pii_leaks = sum(r.pii_leaks_in_output for r in results)
    gate_passed = (
        faithfulness_rate >= min_faithfulness and total_pii_leaks <= max_pii_leaks
    )

    return EvalReport(
        total_cases=total,
        faithfulness_rate=round(faithfulness_rate, 4),
        answer_rate=round(answer_rate, 4),
        total_pii_leaks=total_pii_leaks,
        gate_passed=gate_passed,
        min_faithfulness_threshold=min_faithfulness,
        max_pii_leaks_threshold=max_pii_leaks,
        results=results,
    )


def main() -> int:
    """CLI entry point for the CI Eval Gate."""
    report = run_eval_suite()
    status = "PASSED" if report.gate_passed else "FAILED"
    print(f"=== CI Eval Gate: {status} ===")
    print(f"Total Cases      : {report.total_cases}")
    print(
        f"Faithfulness Rate: {report.faithfulness_rate:.2%} "
        f"(threshold >= {report.min_faithfulness_threshold:.0%})"
    )
    print(f"Answer Rate      : {report.answer_rate:.2%}")
    print(
        f"PII Leaks        : {report.total_pii_leaks} "
        f"(threshold <= {report.max_pii_leaks_threshold})"
    )
    return 0 if report.gate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
