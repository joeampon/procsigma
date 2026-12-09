# Contributing to Procsigma

Thanks for helping. A few rules keep the simulator trustworthy:

1. **No bare floats for property data and model parameters.** These enter through
   `procsigma.Value` with a sigma, a `Source` and a reference. State variables (temperature,
   pressure, composition) may still be plain floats; how they carry uncertainty is decided in
   phase 1.
2. **Every model has a test against published data or a benchmark.**
3. **Physics checks are never skipped.** A change that weakens a balance or consistency check
   needs a written reason in the pull request.
4. **Only open data.** Do not commit values copied from Aspen databanks, the Dortmund Data Bank or
   other licensed sources.

Setup:

```bash
pip install -e ".[dev]"
ruff check .
pytest
```
