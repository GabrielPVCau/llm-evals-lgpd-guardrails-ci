"""Structured LLM-as-a-Judge evaluator with binary rubric and offline CI mode."""

from __future__ import annotations

import os
import re
from typing import Literal

from pydantic import BaseModel, Field

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "but",
        "not",
        "you",
        "all",
        "can",
        "had",
        "her",
        "was",
        "one",
        "our",
        "out",
        "has",
        "have",
        "from",
        "that",
        "this",
        "with",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "how",
        "into",
        "than",
        "then",
        "them",
        "they",
        "been",
        "being",
        "does",
        "did",
        "its",
        "about",
        "could",
        "would",
        "should",
        "there",
        "their",
        "provided",
        "context",
        "para",
        "com",
        "uma",
        "que",
        "dos",
        "das",
        "por",
        "como",
        "sobre",
    }
)

_ABSTENTION_PHRASES = (
    "cannot answer",
    "not enough information",
    "not mentioned in the provided context",
    "outside the provided context",
    "insufficient context",
    "do not have enough information",
    "não há informações suficientes",
    "fora do contexto",
)

_JUDGE_SYSTEM_PROMPT = """You are a strict, deterministic QA evaluation judge.
Evaluate the candidate answer ONLY against the provided context and question.

Rules:
1. Write a concise step-by-step `rationale` BEFORE assigning any score.
2. `faithful_to_context`: 1 if every claim in the answer is directly supported by the context
   (or if the answer properly abstains when the context lacks the answer), else 0.
3. `answered_question`: 1 if the answer directly addresses the user question (or properly
   abstains on an out-of-context question), else 0.
"""


class JudgeVerdict(BaseModel):
    """Binary evaluation verdict with mandatory rationale ordered before scores."""

    rationale: str = Field(
        ...,
        min_length=10,
        description="Step-by-step reasoning justifying the binary scores before scoring.",
    )
    faithful_to_context: Literal[0, 1] = Field(
        ...,
        description="1 if answer is strictly grounded in context, 0 if ungrounded/hallucinated.",
    )
    answered_question: Literal[0, 1] = Field(
        ...,
        description="1 if answer addresses the question or properly abstains, 0 otherwise.",
    )


def _tokenize_content(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9À-ÿ]+", text.lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS}


def _extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", text))


def _is_abstention(answer: str) -> bool:
    lowered = answer.lower()
    return any(phrase in lowered for phrase in _ABSTENTION_PHRASES)


class LLMJudge:
    """Evaluates QA pairs using OpenAI structured outputs or a deterministic offline judge."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        mode: Literal["auto", "openai", "offline"] = "auto",
    ) -> None:
        self.model = model
        self.mode = mode

    def _use_openai(self) -> bool:
        if self.mode == "offline":
            return False
        if self.mode == "openai":
            return True
        return bool(os.getenv("OPENAI_API_KEY"))

    def evaluate(self, question: str, context: str, answer: str) -> JudgeVerdict:
        """Evaluate a single QA response and return a structured JudgeVerdict."""
        if self._use_openai():
            try:
                return self._evaluate_openai(question=question, context=context, answer=answer)
            except ImportError:
                if self.mode == "openai":
                    raise
        return self._evaluate_offline(question=question, context=context, answer=answer)

    def _evaluate_openai(self, question: str, context: str, answer: str) -> JudgeVerdict:
        from openai import OpenAI

        client = OpenAI()
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Context:\n{context}\n\n"
            f"Candidate Answer:\n{answer}"
        )
        completion = client.beta.chat.completions.parse(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=JudgeVerdict,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise ValueError("OpenAI structured output returned no parsed JudgeVerdict")
        return parsed

    def _evaluate_offline(self, question: str, context: str, answer: str) -> JudgeVerdict:
        context_tokens = _tokenize_content(context)
        question_tokens = _tokenize_content(question)
        answer_tokens = _tokenize_content(answer)

        if _is_abstention(answer):
            q_overlap = len(question_tokens & context_tokens)
            q_ratio = q_overlap / max(len(question_tokens), 1)
            if not context.strip() or q_ratio < 0.45:
                rationale = (
                    f"Context lacks sufficient coverage for the question "
                    f"(question-context overlap={q_ratio:.2f}). "
                    "Candidate answer properly abstained without fabricating claims."
                )
                return JudgeVerdict(
                    rationale=rationale,
                    faithful_to_context=1,
                    answered_question=1,
                )
            rationale = (
                f"Context has relevant coverage (overlap={q_ratio:.2f}), "
                "but candidate answer unnecessarily abstained instead of answering."
            )
            return JudgeVerdict(
                rationale=rationale,
                faithful_to_context=1,
                answered_question=0,
            )

        if not context.strip() or not answer_tokens:
            rationale = (
                "Context is empty or candidate answer has no substantive content; "
                "cannot verify grounding."
            )
            return JudgeVerdict(
                rationale=rationale,
                faithful_to_context=0,
                answered_question=0,
            )

        grounded_tokens = answer_tokens & context_tokens
        grounding_ratio = len(grounded_tokens) / len(answer_tokens)

        answer_numbers = _extract_numbers(answer)
        context_numbers = _extract_numbers(context)
        ungrounded_numbers = answer_numbers - context_numbers

        is_faithful: Literal[0, 1] = (
            1 if (grounding_ratio >= 0.45 and not ungrounded_numbers) else 0
        )

        q_answer_overlap = len(question_tokens & answer_tokens)
        is_answered: Literal[0, 1] = 1 if (q_answer_overlap >= 1 or len(answer_tokens) >= 4) else 0

        rationale = (
            f"Grounding token overlap is {grounding_ratio:.2f} "
            f"({len(grounded_tokens)}/{len(answer_tokens)} tokens in context). "
            f"Ungrounded numeric claims: {sorted(ungrounded_numbers) or 'none'}. "
            f"Question-answer overlap: {q_answer_overlap} tokens."
        )
        return JudgeVerdict(
            rationale=rationale,
            faithful_to_context=is_faithful,
            answered_question=is_answered,
        )
