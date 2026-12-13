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
> rigorous column, all with uncertainty). Of the five benchmarks only B1 has a runner and a
> DWSIM reference run; it has no Aspen Plus reference yet, and the others are specifications only.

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

- **Pure components**: critical constants and acentric factor from the open `chemicals` library;
  DIPPR-101 vapor pressure and DIPPR-106 heat of vaporization from Procsigma's own fits to the
  CoolProp reference equations of state (124 compounds, `data/pure_open.json`). Each is a
  `Value` tagged with its source. Perry's Handbook tables are read from `chemicals` at run time
  only for a compound with no such fit (1-butanol) or on request, and none of their values are
  shipped (`docs/data-licenses.md`).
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

- **Vapor pressure**: the sigma of each DIPPR-101 fit combines, in quadrature, the reference
  equation of state's own uncertainty with the fit's RMS deviation from it
  (`scripts/fit_open_pure_coefficients.py`). Ethanol's EOS states ±1 % for vapor pressure
  (Schroeder et al. 2014), so ethanol comes out at 1.0 %. Water's EOS uncertainty is assumed
  at 0.2 % (0.23 % with the fit), and compounds whose EOS paper has not been checked, methanol
  included, get an assumed 1 %. Perry's fits used on request or as a fallback keep their
  deviations from the same EOS (`scripts/psat_sigma_from_reference_eos.py`) or a 1 % default.
- **Binary parameters**: `procsigma.fit.fit_vle` regresses NRTL (or any) parameters to bubble-point
  data and stores their full covariance, so correlated parameters such as b12 and b21 propagate
  correctly. `scripts/fit_binary.py <system>` runs the whole pipeline on measured data from the
  NIST ThermoML archive (every study cited in `data/vle/README.md`).
- **Model error, calibrated on held-out studies**: `procsigma.calibrate.loso_calibrate` refits with
  one study left out at a time and sizes a Gibbs-Duhem-consistent model-error term
  (g^E/RT = delta x1 x2) so the held-out residuals match their predicted sigma. The nested check
  then calibrates without each study and scores it. By default only the sigma_delta step is
  nested: the held-out refits are not redone without the scored study, so the nested figures
  in the table below are the fast version (`--full-nested` redoes the refits too).

  | System | Points / studies | Reduced chi-square | Bubble-T RMSE, ChemSep -> fit | Held-out 2-sigma coverage, fit only -> calibrated (nested) | sigma_delta |
  | --- | --- | --- | --- | --- | --- |
  | Ethanol-water | 214 / 12 | 19.6 | 0.61 K -> 0.50 K | 64 % -> 94 % (93 %) | 0.17 |
  | Methanol-water | 71 / 5 | 14.0 | 0.48 K -> 0.45 K | 73 % -> 94 % (94 %) | 0.16 |

  **What the data says about our uncertainties:** published studies disagree with each other by
  far more than their typical stated precision, so a fit's covariance alone undercovers held-out
  data badly. A single calibrated model-error term fixes the coverage in both systems, and its size
  is 0.16 to 0.17. With 12 ethanol-water studies the best fit has alpha = 0.016 and large b12,
  b21 (-3060 and 4090 K), and a start from ChemSep's parameters ends in a worse minimum
  (reduced chi-square 25.5). So `scripts/fit_binary.py` runs every fit, the full one and each
  held-out refit, from the same fixed starts (ChemSep's parameters, and ChemSep's b with
  alpha = 0.05) and keeps the lowest chi-square on that fit's own training data. Nothing
  depends on a previously saved fit, and a held-out study cannot steer its own refit: with
  the old warm start from the all-data fit, 2 of the 12 ethanol-water refits landed in a
  different minimum, moving those studies' predictions by up to 0.9 K. The data cannot pin
  down NRTL's three parameters separately, and these values should not be reused outside this
  temperature and pressure range.
  `procsigma.data.calibrated("<system>")` loads each calibrated parameter set.
- **Heat of vaporization**: built the same way. Ethanol's EOS states no Hvap uncertainty, so its
  ±1 % vapor pressure value is used (Hvap follows from the vapor pressure curve), giving 1.1 %;
  measured values at the boiling point sit 0.9 to 1.5 % below the EOS, which supports that.
  Water: 0.5 % assumed. At B1's temperatures (340 to 380 K) Perry's ethanol fit and the new one
  are both within 0.55 % of the EOS; Perry's range-wide RMS of 3.7 % came from above 450 K.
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

| Output | ChemSep parameters, default sigmas, no model-error term | Calibrated to measured data |
| --- | --- | --- |
| Distillate ethanol | 0.841 ± 0.016 | 0.840 ± 0.046 |
| Bottoms ethanol | 0.0084 ± 0.0019 | 0.0086 ± 0.0057 |
| Condenser duty | 479.3 ± 4.4 kW | 485.3 ± 5.1 kW |
| Reboiler duty | 489.3 ± 4.5 kW | 502.6 ± 5.5 kW |

The first column is for the solver test against Aspen with shared parameters. Its error bars
come only from Procsigma's default sigmas on ChemSep's NRTL parameters (5 % on each b_ij,
0.02 on alpha; ChemSep gives none) and from the pure-component data. It has no model-error
term, so it does not cover the gap to the calibrated column: the two reboiler duties differ by
13 kW, about three times the first column's sigma. The second column is the honest answer.

Ethanol's heat of vaporization sets most of each duty bar (4.38 of the 4.42 kW on the shared
condenser), at the 1.1 % sigma described above. With the earlier 0.5 % floor the shared bar
was 2.1 kW, and with Perry's range-wide 3.7 % it was 15 kW; the duties themselves moved by
less than 0.3 kW between the three.

A 200-sample Monte Carlo (`scripts/mc_b1.py`, results in
`benchmarks/results/b1_ethanol_water_column_mc_*.json`) agrees with the linear sigmas: Monte
Carlo spread over linear sigma is 0.99 to 1.01 for the shared column (200 of 200 converged) and
0.98 for all four outputs of the calibrated column (199 converged, 1 failed). The calibrated
duty spreads are 5.05 kW (condenser) and 5.38 kW (reboiler). The distillate distribution is
skewed, though: the azeotrope caps it, so its Monte Carlo 95 % range is 0.737 to 0.909 and the
mean is 0.829, not 0.840. Read ±2 sigma on distillate purity as approximate.

B1 has a DWSIM 9.0.5 reference run ([`benchmarks/dwsim`](benchmarks/dwsim)). With the same data,
DWSIM matches Procsigma's column to 0.07 kW in both duties, once a DWSIM 9.0.5 error in its NRTL
excess enthalpy is corrected. With its own data, DWSIM falls inside the Monte Carlo 95 % range of
every output, shared and calibrated. The Aspen Plus reference run is still to come.

## Liquid-liquid equilibrium (experimental)

`PropertyPackage.lle_TP(T, z)` splits a liquid feed into two liquids, and
`mutual_solubility(T)` gives a binary's two liquid compositions. A tangent-plane test with
several trial phases decides whether a split exists. The two-liquid flash then reuses the
VLE flash's implicit step, so compositions and phase fractions carry uncertainty too.
Activity-coefficient methods only. `lle_TP` itself does not check for a vapor; for that use
`phase_split(T, P, z)`, which also finds vapor + two-liquid states (`procsigma.props.vlle`,
NRTL and ideal gas only).

Butanol-water (for B2): 51 mutual-solubility points from 17 ThermoML studies, 288 to 366 K
(`data/lle/README.md`), fitted with `scripts/fit_lle_binary.py`.

- ChemSep's NRTL parameters, which come from VLE, miss the measured compositions by a factor of
  about 2 (RMS error in ln x of 0.66). For example, at 25 °C they put the aqueous phase at
  0.006 butanol where the data say 0.019.
- NRTL with constant b and alpha cannot follow the temperature trend (reduced chi-square 90).
  With temperature-dependent tau (a_ij + b_ij/T, five parameters), the RMS error in ln x is
  0.05 (reduced chi-square 3.5 against an assumed 3 % data uncertainty).
- LLE-only fit: held-out 2-sigma coverage goes from 78 % to 90 % with the calibrated error
  term (sigma_delta = 0.053, nested check 90 %, 46 of 51 rows).
- Joint fit to the same LLE rows plus one measured three-phase point (Gomis et al. 2014,
  365.85 K at 101.3 kPa; `scripts/fit_vle_lle_binary.py`): nested coverage 92 % (48 of 52
  rows; 48 of 51 LLE rows). This is the fit `calibrated("butanol_water", "vle_lle")` loads and
  B2 uses. It has no VLE data in it.
- Where that gain comes from: the fit puts the three-phase point at 366.8 K, about 1 K above
  the measurement. That single row widens the error term from 0.054 to 0.061, and the wider
  term covers two more LLE rows. Calibrated on the LLE rows alone, coverage is 90 % again
  (`tests/test_vlle.py` checks this). Data that remove the 1 K misfit, such as measured VLE at
  101.3 kPa, will likely take the gain back unless they also improve the fit.
- 92 % is consistent with the 95 % target but does not show it. With 52 rows, a true 95 %
  rate gives 48 or fewer covered 26 % of the time (95 % interval for 48 of 52: 82 % to 98 %),
  and rows from one study are not independent. Calibrating to 95 % coverage instead of
  mean z^2 = 1 gives the same nested 92 %.
- The fitted parameters predict 0.22 butanol in the vapor at the three-phase point, against
  0.246 measured (Gomis et al. 2018, `procsigma.data.VLLE_VAPOR`).
- Measured VLE at 101.3 kPa is now shipped (15 points, Lladosa et al. 2008,
  `data/vle/README.md`), but it is not in B2's fit. A refit with it
  (`scripts/fit_vle_lle_binary.py --with-vapor --out PATH`, kept on the branch
  `claude/butanol-water-vle-refit`) moved the three-phase temperature to 365.50 K, but put
  the organic liquid at B2's 40 °C decanter at 0.507 butanol (0.479 now; measured 0.470 to
  0.484) and dropped nested coverage to 76 % (63 of 83 rows). All the VLE comes from one
  study, so leaving it out means predicting boiling from liquid-liquid data alone, which
  missed by up to about 3 K.

`procsigma.data.calibrated("butanol_water", "lle")` loads the LLE-only set and
`calibrated("butanol_water", "vle_lle")` the joint fit.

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
