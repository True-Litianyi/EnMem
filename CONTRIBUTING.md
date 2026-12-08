# Contributing to EnMem

We welcome bug reports, benchmark extensions, new System-2 LLM adapters, and lithography / calibration contributions.

## Development Setup

```bash
git clone https://github.com/True-Litianyi/EnMem.git
cd EnMem
pip install -e ".[dev]"
```

## Quality Checks Before Opening a PR

1. Run static lint checks:
   ```bash
   ruff check enmem benchmarks tests
   ```
2. Run the full unit test suite:
   ```bash
   pytest -v
   ```
3. Ensure benchmarks preserve strict train/test sample-ID and layout-ID disjointness.

## Extending System-2 Backends or Downstream Agents

- Implement `BaseSystem2Client` in `enmem/model_runner/system2_client.py` for new LLM endpoints.
- Implement custom non-oracle auditors alongside `LLMPolicyAuditor` and `TfidfPolicyAuditor` in `enmem/auditor.py`.
- Add physical-tool or EDA candidate-ranking adapters under `enmem/integrations/` or `enmem/litho_vpe/`.
