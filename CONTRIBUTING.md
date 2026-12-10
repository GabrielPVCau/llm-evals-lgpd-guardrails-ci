# Contributing

Thank you for your interest in contributing to `llm-evals-lgpd-guardrails-ci`!

## Development Setup

1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -e ".[dev]"
   ```

2. Run linting and tests before opening a pull request:
   ```bash
   ruff check .
   pytest -v
   ```

## Adding Golden Dataset Cases

- Add new curated Q&A cases to `data/golden_dataset.json`.
- Never include real personal data (CPF, RG, phone numbers, or real emails) in test fixtures; use synthetic/fictitious values only.
- Ensure the CI Eval Gate (`faithfulness >= 0.85` and `pii_leaks == 0`) passes locally before pushing.
