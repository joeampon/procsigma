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

> **Status: experimental (early phase 1).** Nothing here is ready for real use. The property
> engine's first slice works (pure-component data, Peng-Robinson, NRTL, bubble/dew/flash, a
> rigorous column, all with uncertainty). Of the five benchmarks only B1 has a runner, and it has
> no Aspen Plus or DWSIM reference results yet; the others are specifications only.

## Roadmap

| Phase | Timing | Output |
| --- | --- | --- |
| 0. Foundations | Dec 2026 to Feb 2027 | Repo, tests, CI, open data audit, five frozen benchmarks |
| 1. Property engine with uncertainty | Mar 2027 to Mar 2028 | JAX property package plus an ML excess-Gibbs model; paper 1 |
| 2. Differentiable flowsheet core | Apr 2028 to 2029 | Core units and solvers; benchmarks against Aspen Plus and DWSIM |
| 3. Version 1.0 | 2030 | Rigorous columns and reactors, built-in TEA and LCA |
| 4. AI assist and web interface | 2031 on | ML initialization, surrogates, MCP server, web UI |

## Property engine (phase 1, first slice, experimental)

```python
from procsigma.props import PropertyPackage

pkg = PropertyPackage.nrtl(["ethanol", "water"])  # ChemSep NRTL parameters
res = pkg.bubble_T(P=101325.0, x=[0.894, 0.106])
res["T"].value   # Value(351.24 ± 0.25, FITTED, ref='T'); measured azeotrope 351.3 K
res["T"].top(3)  # the parameters that dominate that ± 0.25 K
```

What is in it:

- **Pure components** from the open `chemicals` library: critical constants, acentric factor and
  DIPPR-101 vapor pressure, each a `Value` tagged with its source table.
- **Peng-Robinson** (1976) for mixtures with k_ij, matching the `thermo` library to 1e-9.
- **NRTL** with ChemSep binary parameters, matching `thermo` and passing a Gibbs-Duhem check.
- **Bubble T/P, dew T/P and isothermal flash** for ideal, NRTL (gamma-phi) and PR (phi-phi).
- **Uncertainty through the solvers.** Each solve ends with one Newton step written in JAX, so
  every result has exact derivatives with respect to every parameter (implicit function theorem).
  `propagate` turns those into a standard uncertainty, an uncertainty budget and a source tag
  (the weakest source among the parameters the result depends on). A test checks the linear
  estimate against Monte Carlo.
- **Physics checks.** Two-phase results must pass the equilibrium residual and mass balance, and an
  EOS bubble or dew point must not be the trivial root (both phases at the same density). A
  single-phase flash is confirmed with a tangent-plane stability test, and reports its margin to
  the phase boundary with uncertainty and the probability that the phase label is right.
- **Domain checks.** Feeds and conditions are validated. Outside a vapor pressure fit's
  temperature range the result is flagged, its sigma widened and its source set to PREDICTED.

Not handled yet: liquid-liquid splits, enthalpy and energy balances, SRK. A fit treats the
parameters it does not fit (vapor pressure, alpha) as exact.

Where the sigmas come from:

- **Vapor pressure**: for 64 compounds, the sigma of each DIPPR-101 fit is its RMS deviation from
  the CoolProp reference equation of state between 1 kPa and 0.98 Tc (0.2 % floor), regenerated
  by `scripts/psat_sigma_from_reference_eos.py`. Water comes out at 0.2 %, ethanol 0.43 %,
  methanol 1.5 %. Other compounds keep a 1 % default.
- **Binary parameters**: `procsigma.fit.fit_vle` regresses NRTL (or any) parameters to bubble-point
  data and stores their full covariance, so correlated parameters such as b12 and b21 propagate
  correctly. For ethanol-water, 107 measured points from five published studies (NIST ThermoML,
  cited in `data/vle/README.md`) give b12 = 148 ± 12 K, b21 = 549 ± 6 K, alpha = 0.65 ± 0.02
  (`scripts/fit_ethanol_water_nrtl.py`). Bubble-T RMSE drops from 0.49 K (ChemSep) to 0.35 K.
  **What the data says about our uncertainties:** the studies disagree with each other by more
  than their typical stated precision (reduced chi-square 8.8), and only 65 to 78 % of measured
  points fall within 2 sigma of our predictions where 95 % should. The current sigmas are too
  small. Calibrating them against held-out studies is the next step.
- **Critical constants**: still documented defaults per source table (`DEFAULT_REL_SIGMA`).

Every reference says which of these applies.

Units are SI throughout: K, Pa, mole fractions.

## First unit operation: rigorous distillation column (experimental)

`procsigma.units.distillation_column` solves the full MESH equations (RadFrac-style numbering,
total condenser, kettle reboiler, reflux ratio and distillate specs) with Newton, after a
bubble-point initialization. Liquid enthalpy is ideal gas minus DIPPR-106 heat of vaporization plus
NRTL excess enthalpy. Every output carries uncertainty through the same implicit step.

Benchmark B1 (ethanol-water, 30 stages) runs end to end: `python benchmarks/run.py b1`.

| Output | Procsigma |
| --- | --- |
| Distillate ethanol | 0.845 ± 0.015 |
| Bottoms ethanol | 0.0079 ± 0.0018 |
| Condenser duty | 479 ± 8 kW |
| Reboiler duty | 489 ± 8 kW |

The linear sigmas agree with a 200-sample Monte Carlo within 5 %. The Aspen Plus and DWSIM
reference runs are still to come, so B1 is not yet a comparison.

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
