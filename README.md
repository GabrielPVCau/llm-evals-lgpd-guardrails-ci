[🇺🇸 English](README.md) · [🇧🇷 Português](README.pt-BR.md)

# LLM Evals & LGPD Guardrails CI Gate

[![CI Eval Gate](https://github.com/GabrielPVCau/llm-evals-lgpd-guardrails-ci/actions/workflows/ci.yml/badge.svg)](https://github.com/GabrielPVCau/llm-evals-lgpd-guardrails-ci/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063.svg)](https://docs.pydantic.dev/)
[![Pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg)](https://docs.pytest.org/)
[![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64.svg)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Automated **LLM Evaluation Pipeline (LLM-as-a-Judge)** and **Deterministic LGPD/PII Guardrails** running as a **GitHub Actions CI/CD Quality Gate**.

Designed to catch prompt regressions, hallucinations, and Brazilian PII leaks (`CPF`, `RG`, `E-mail`, `Phone`) before code or prompt changes reach `main`.

---

## CI/CD Eval Gate Architecture

```mermaid
flowchart LR
    PR["Pull Request / Push"] --> LGPD["Deterministic LGPD Guardrails<br/>(CPF, RG, E-mail, BR Phone)"]
    LGPD --> Dataset["Golden Dataset<br/>(15 Curated Q&A Cases)"]
    Dataset --> Judge["Binary LLM-as-a-Judge<br/>(Rationale First · temp=0)"]
    Judge --> Gate{"CI Quality Gate<br/>Faithfulness >= 85%<br/>PII Leaks == 0"}
    Gate -- "Pass" --> Merge["Ready to Merge"]
    Gate -- "Fail" --> Block["Block PR & Report Regression"]
```

---

## Why Binary Rubric (0/1) + Rationale Before Score?

In production evaluation pipelines, **1–5 Likert scales** suffer from calibration drift (e.g., models inconsistently picking `3` vs `4`) and noisy threshold comparisons across runs.

This pipeline enforces two evidence-based design choices in `JudgeVerdict`:

1. **Strict Binary Rubric (`0 | 1`)**:
   - `faithful_to_context`: `1` if every claim is strictly grounded in the retrieved context (or properly abstains when out-of-context), `0` if any claim or number is fabricated.
   - `answered_question`: `1` if the response addresses the user query (or properly abstains), `0` otherwise.
   - Binary scores turn ambiguous quality debates into clear, reproducible CI pass/fail metrics (`faithfulness_rate >= 0.85`).

2. **Mandatory `rationale` Before Score (`temperature=0`)**:
   - In `JudgeVerdict`, `rationale` is declared **first** in the Pydantic schema, forcing autoregressive structured-output generation to reason step-by-step *before* committing to `0` or `1`.
   - Combined with `temperature=0`, this reduces variance and produces auditable explanations for every failed case.

3. **Zero-Cost Deterministic CI Mode + OpenAI Support**:
   - When `OPENAI_API_KEY` is set, `LLMJudge` uses `openai.OpenAI` with structured outputs (`temperature=0`).
   - When `OPENAI_API_KEY` is absent (such as default PR checks), `LLMJudge` automatically runs its deterministic offline evaluator so CI stays fast, free, and 100% reproducible.

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/GabrielPVCau/llm-evals-lgpd-guardrails-ci.git
cd llm-evals-lgpd-guardrails-ci
pip install -e ".[dev]"

# 2. Run linter and CI test suite
ruff check .
python -m pytest -v

# 3. Run the Golden Dataset Eval Gate
python -m evals_guardrails.runner
```

To run the judge against OpenAI instead of the deterministic offline evaluator:

```bash
pip install -e ".[openai]"
export OPENAI_API_KEY="sk-..."
python -m evals_guardrails.runner
```

---

## Project Structure

```text
llm-evals-lgpd-guardrails-ci/
├── .github/
│   ├── dependabot.yml             # Weekly pip & GitHub Actions updates
│   └── workflows/
│       └── ci.yml                 # Ruff + Pytest + Golden Dataset CI Gate
├── data/
│   └── golden_dataset.json        # 15 curated Q&A cases (grounded, PII, out-of-context)
├── src/
│   └── evals_guardrails/
│       ├── __init__.py
│       ├── guardrails.py          # Deterministic LGPD PII detector/masker + EvalResponse
│       ├── judge.py               # Binary LLM-as-a-Judge (OpenAI + offline CI mode)
│       └── runner.py              # Golden dataset runner & CI threshold enforcement
├── tests/
│   └── test_evals.py              # Pytest CI gate & prompt-regression tests
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
├── README.md
├── README.pt-BR.md
└── SECURITY.md
```

---

## Sample Eval Gate Report

```text
=== CI Eval Gate: PASSED ===
Total Cases      : 15
Faithfulness Rate: 100.00% (threshold >= 85%)
Answer Rate      : 100.00%
PII Leaks        : 0 (threshold <= 0)
```
