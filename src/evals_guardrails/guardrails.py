"""Deterministic LGPD/PII detection, masking, and Pydantic output validation."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

PIIType = Literal["CPF", "EMAIL", "PHONE", "RG"]

_CPF_FORMATTED_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
_CPF_UNFORMATTED_RE = re.compile(r"\b\d{11}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RG_RE = re.compile(r"\b\d{1,2}\.\d{3}\.\d{3}-[\dXx]\b")
_PHONE_RE = re.compile(r"(?:\+55\s?)?(?:\(?\d{2}\)?\s?)(?:9\d{4}|\d{4})-?\d{4}\b")

_REDACTION_TOKENS: dict[PIIType, str] = {
    "CPF": "[CPF_REDACTED]",
    "EMAIL": "[EMAIL_REDACTED]",
    "PHONE": "[PHONE_REDACTED]",
    "RG": "[RG_REDACTED]",
}


class PIIFinding(BaseModel):
    """Represents a single deterministic PII match found in text."""

    pii_type: PIIType
    match: str
    start: int
    end: int


class RedactionResult(BaseModel):
    """Result of deterministic LGPD PII detection and masking."""

    sanitized_text: str
    findings: list[PIIFinding] = Field(default_factory=list)
    has_pii: bool = False


class EvalResponse(BaseModel):
    """Validated structured response schema enforced on LLM outputs."""

    answer: str = Field(..., min_length=1, description="Final response text")
    citations: list[str] = Field(default_factory=list, description="Context snippets used")
    grounded: bool = Field(default=True, description="Whether answer is grounded in context")
    pii_redacted: bool = Field(default=True, description="Whether LGPD PII masking was applied")


def _is_valid_cpf_digits(digits: str) -> bool:
    """Validate 11-digit Brazilian CPF check digits using mod-11."""
    if len(digits) != 11 or digits == digits[0] * 11:
        return False

    for check_pos in (9, 10):
        total = sum(int(digits[i]) * (check_pos + 1 - i) for i in range(check_pos))
        remainder = (total * 10) % 11
        expected = 0 if remainder == 10 else remainder
        if int(digits[check_pos]) != expected:
            return False
    return True


def _overlaps(start: int, end: int, occupied: list[tuple[int, int]]) -> bool:
    return any(not (end <= occ_start or start >= occ_end) for occ_start, occ_end in occupied)


def detect_pii(text: str) -> list[PIIFinding]:
    """Detect Brazilian LGPD PII (CPF, e-mail, RG, and BR phone) deterministically."""
    findings: list[PIIFinding] = []
    occupied: list[tuple[int, int]] = []

    def _collect(pattern: re.Pattern[str], pii_type: PIIType, validator: Any = None) -> None:
        for match in pattern.finditer(text):
            start, end = match.span()
            if _overlaps(start, end, occupied):
                continue
            value = match.group(0)
            if validator is not None and not validator(value):
                continue
            occupied.append((start, end))
            findings.append(PIIFinding(pii_type=pii_type, match=value, start=start, end=end))

    _collect(_CPF_FORMATTED_RE, "CPF")
    _collect(_CPF_UNFORMATTED_RE, "CPF", validator=_is_valid_cpf_digits)
    _collect(_EMAIL_RE, "EMAIL")
    _collect(_RG_RE, "RG")
    _collect(_PHONE_RE, "PHONE")

    findings.sort(key=lambda item: item.start)
    return findings


def mask_pii(text: str) -> RedactionResult:
    """Mask all detected LGPD PII occurrences with deterministic placeholder tokens."""
    findings = detect_pii(text)
    if not findings:
        return RedactionResult(sanitized_text=text, findings=[], has_pii=False)

    parts: list[str] = []
    cursor = 0
    for finding in findings:
        parts.append(text[cursor : finding.start])
        parts.append(_REDACTION_TOKENS[finding.pii_type])
        cursor = finding.end
    parts.append(text[cursor:])

    return RedactionResult(
        sanitized_text="".join(parts),
        findings=findings,
        has_pii=True,
    )


def has_pii_leak(text: str) -> bool:
    """Return True if any unmasked LGPD PII remains in text."""
    return len(detect_pii(text)) > 0


def validate_eval_response(payload: dict[str, Any] | str) -> EvalResponse:
    """Parse and validate an LLM payload into EvalResponse, enforcing zero PII leaks."""
    if isinstance(payload, str):
        data = json.loads(payload)
    else:
        data = payload

    response = EvalResponse.model_validate(data)
    if has_pii_leak(response.answer):
        raise ValueError("LGPD guardrail violation: unmasked PII detected in EvalResponse.answer")
    return response
