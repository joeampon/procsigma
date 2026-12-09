# Procsigma

An open, differentiable process simulator where every number carries its uncertainty and its source.

Procsigma does the standard work of a sequential-modular simulator like Aspen Plus (property methods,
flash, unit operations, recycle convergence) and adds what those tools lack:

- **Uncertainty and provenance on every number.** Each property is tagged measured, correlated,
  fitted, predicted or assumed, with a standard uncertainty that flows through to the final results.
- **ML-filled property data.** Where measured data is missing, thermodynamically consistent ML models
  predict it, and say how confident they are.
- **A differentiable core in JAX.** The same unit equations are solved unit by unit (robust, easy to
  debug) or all at once (fast optimization), with exact gradients.
- **Physics has the final say.** Every result, including anything an AI suggests, must pass mass and
  energy balance, Gibbs-Duhem and phase stability checks.

> **Status: experimental scaffold (phase 0).** Nothing here is ready for real use. The benchmarks are
> specifications only: there are no reference results, runners or comparisons yet.

## Roadmap

| Phase | Timing | Output |
| --- | --- | --- |
| 0. Foundations | Dec 2026 to Feb 2027 | Repo, tests, CI, open data audit, five frozen benchmarks |
| 1. Property engine with uncertainty | Mar 2027 to Mar 2028 | JAX property package plus an ML excess-Gibbs model; paper 1 |
| 2. Differentiable flowsheet core | Apr 2028 to 2029 | Core units and solvers; benchmarks against Aspen Plus and DWSIM |
| 3. Version 1.0 | 2030 | Rigorous columns and reactors, built-in TEA and LCA |
| 4. AI assist and web interface | 2031 on | ML initialization, surrogates, MCP server, web UI |

## Benchmarks

[`benchmarks/`](benchmarks) holds five benchmark **specifications**. Running them against Aspen Plus
and DWSIM on every release is the goal, not current behavior: the reference cases, runners and
comparisons are built in phases 0 to 2.

## Quick start

```bash
pip install -e ".[dev]"
pytest
```

```python
from procsigma import Source, Value

k = Value(0.82, 0.04, Source.PREDICTED, ref="ML gE model v0")
x = Value(0.30, 0.001, Source.MEASURED)
print(k * x)  # Value(0.246 ± 0.012028, PREDICTED)
```

## Known limitations of `Value`

- **Inputs are assumed independent.** Sigma is combined in quadrature, which is wrong for correlated
  inputs such as NRTL parameter pairs or the coefficients of one correlation. Correlated inputs need
  a covariance or Monte Carlo treatment, planned for the property engine.
- **Arithmetic drops references and lineage.** A result keeps the weakest `Source` but loses each
  input's `ref` and any record of which inputs contributed how much uncertainty. An uncertainty
  budget is planned.
- **No units yet.**

## License

Apache-2.0. See [LICENSE](LICENSE).
