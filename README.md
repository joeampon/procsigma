# Procsigma

The open process simulator you can trust for uncertainty: every number carries an error bar
that has been checked against measured data, and a record of where it came from.

Procsigma is not a free Aspen Plus, and does not try to match its breadth. Commercial
simulators give one number per property and no way to know how wrong it might be. Procsigma
aims at the research use that needs that answer:

- **Error bars checked against reality.** Parameters are fitted to open measured data with their
  covariance, and the remaining model error is calibrated on studies held out from the fit, so
  roughly 95 % of new measurements should fall within 2 sigma. That claim is tested, not assumed.
- **Provenance on every number.** Each value is tagged measured, correlated, fitted, predicted or
  assumed, with its reference, and every result reports which inputs drive its uncertainty.
- **A differentiable core in JAX.** Solvers end in one implicit Newton step, so every result has
  exact derivatives with respect to every parameter: for uncertainty now, for optimization later.
- **Physics has the final say.** Results must pass balance, equilibrium and stability checks,
  including anything an ML model or AI assistant suggests later.

Standard simulator features (more property methods, reactors, recycles, units of measure) grow
over the years, benchmarked in the open against Aspen Plus and DWSIM.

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
  points fall within 2 sigma of our predictions where 95 % should. The fit's covariance
  alone is too small.
- **Model error, calibrated on held-out studies**: `procsigma.calibrate.loso_calibrate` refits with
  one study left out at a time and sizes a Gibbs-Duhem-consistent model-error term
  (g^E/RT = delta x1 x2) so the held-out residuals match their predicted sigma. For ethanol-water,
  sigma_delta = 0.11. Within-2-sigma coverage of held-out measurements goes from 58 % to 94 %,
  and in a nested check (calibrate on four studies, score the fifth) it is 93 % (T 94 %, y 91 %).
  `procsigma.data.ethanol_water_calibrated()` loads this parameter set.
- **Heat of vaporization**: like vapor pressure, sigma from RMS deviation against CoolProp
  reference EOS (water 0.5 %, ethanol 3.7 % over 267 to 489 K; nearer 1 % around its boiling
  point, so this is conservative for B1).
- **Critical constants and ideal-gas Cp**: still documented defaults (`DEFAULT_REL_SIGMA`,
  `CP_REL_SIGMA`).

Every reference says which of these applies.

Units are SI throughout: K, Pa, mole fractions.

## First unit operation: rigorous distillation column (experimental)

`procsigma.units.distillation_column` solves the full MESH equations (RadFrac-style numbering,
total condenser, kettle reboiler, reflux ratio and distillate specs) with Newton, after a
bubble-point initialization. Liquid enthalpy is ideal gas minus DIPPR-106 heat of vaporization plus
NRTL excess enthalpy. Every output carries uncertainty through the same implicit step.

Benchmark B1 (ethanol-water, 30 stages) runs end to end: `python benchmarks/run.py b1`.

| Output | ChemSep parameters, default sigmas | Calibrated to measured data |
| --- | --- | --- |
| Distillate ethanol | 0.845 ± 0.015 | 0.861 ± 0.028 |
| Bottoms ethanol | 0.0079 ± 0.0018 | 0.0060 ± 0.0035 |
| Condenser duty | 479 ± 15 kW | 479 ± 15 kW |
| Reboiler duty | 489 ± 15 kW | 491 ± 15 kW |

The first column is for the solver test against Aspen with shared parameters; the second is the
honest answer. Linear sigmas agree with a 200-sample Monte Carlo within 5 %. The Aspen Plus and DWSIM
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
