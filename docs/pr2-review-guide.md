# PR 2 review guide

PR 2 is frozen: no new features until it is reviewed and merged as an experimental
integration branch. This guide covers the eight areas flagged as high risk. Each section
names the code, what the tests check, and what is weak or untested. "Checked" means a test
or a run listed here. Anything else is marked as not checked.

Suggested reading order, if the PR is reviewed in parts:

1. Core thermodynamics and VLE: `props/component.py`, `psat.py`, `cubic.py`, `nrtl.py`,
   `equilibrium.py`, `package.py` (up to `lle_TP`), `tests/test_props.py`
2. Uncertainty, covariance and calibration: `uncertainty.py`, `fit.py`, `calibrate.py`,
   `tests/test_fit.py`, `tests/test_calibrate.py`
3. Data pipelines and LLE: `data/`, `scripts/fit_binary.py`, `scripts/fit_lle_binary.py`,
   `package.py` (`lle_TP` onward), `tests/test_measured_vle.py`, `tests/test_lle.py`
4. Rigorous column and B1: `units/column.py`, `benchmarks/run.py`, `scripts/mc_b1.py`,
   `tests/test_column.py`

## 1. Peng-Robinson root selection and near-critical behavior

- Code: `cubic.z_roots`. The vapor root comes from Newton started above the largest root.
  The liquid root comes from Newton started at Z = B, used only if the cubic is increasing
  there; otherwise the liquid takes the vapor root (one real root). One Newton step with
  live A, B gives the derivatives.
- Checked: PR ln phi and volumes match `thermo` to 1e-9. Bubble P, dew T and flash for
  methane-propane match `thermo` to 1e-6. Pure propane saturation matches `thermo`.
  The bubble/dew solver rejects the trivial root (equal phase densities).
- Weak or not checked:
  - No test within about 5 % of a mixture critical point.
  - When there is a single real root, it is labeled by which branch it came from. No
    volume- or Gibbs-energy-based phase identification is done, so a supercritical fluid
    can be called "liquid".
  - No PR enthalpy (it raises `NotImplementedError`).

## 2. Flash phase identification and stability margins

- Code: `equilibrium.solve_flash`, `stability_test`, `package.flash_TP`, `_single_phase`.
- Checked: a single-phase answer is confirmed with a Michelsen tangent-plane test against
  the other phase, and the flash restarts if that test fails. There are tests 0.05 K on
  either side of a bubble point. Single-phase results report the margin to the phase
  boundary with its sigma, and the probability that the phase label is right.
- Weak or not checked:
  - The VLE stability test uses one trial phase, started from Wilson K-values. It is not a
    global search.
  - `flash_TP` does not check for a second liquid. `lle_TP` is a separate call, and no
    routine combines the two (no VLLE).
  - The "phase probability" assumes a Gaussian margin. Near a boundary, that is a
    first-order approximation.

## 3. Correlated uncertainty and covariance

- Code: `ParamSet.correlate` checks that a covariance matrix is symmetric and positive
  semi-definite and that each entry is in only one group. `propagate` adds J C J^T for
  each group and reports it as one `group:<name>` line in the budget.
- Checked: linear sigmas agree with Monte Carlo within 15 % for a bubble point (400
  samples) and within 7 % for B1 (200 samples, correlated groups sampled jointly). Implicit
  derivatives match finite differences to 1e-4 relative.
- Weak or not checked:
  - Fit covariances are scaled up by the reduced chi-square, which assumes the misfit is
    spread evenly across points.
  - The budget reports a correlated group as one line, so it does not say which parameter
    in the group matters.
  - Default sigmas are still used for Tc, Pc, omega and ideal-gas Cp.

## 4. NRTL parameter identifiability

Correlations of the fitted parameters (from `data/nrtl_fits/*.json`):

| Fit | Parameters | Largest correlation | Condition number of the correlation matrix |
| --- | --- | --- | --- |
| Ethanol-water VLE, 12 studies | b12, b21, alpha | -1.000 (b12, b21) | 1.8e5 |
| Methanol-water VLE, 5 studies | b12, b21, alpha | -0.999 | 1.3e4 |
| Butanol-water LLE, 17 studies | a12, a21, b12, b21, alpha | -0.999 (a21, b21) | 2.5e3 |

- These parameters are not separately identifiable. Predictions inside the data range are
  still constrained, because propagation uses the full covariance. The individual values
  are not physically meaningful, though: ethanol-water has alpha = 0.03 and b near ±2000 K.
- Not done: regularization, fixing alpha, or a reduced parameterization. Any of these
  would change the published numbers.

## 5. LLE calibration and coverage

- Code: `lle_stability`, `lle_TP`, `mutual_solubility`, `fit_lle`, `loso_calibrate_lle`.
- Checked:
  - A symmetric model gives a symmetric split, and the activities are equal in both
    liquids to 1e-9.
  - Weakly non-ideal and ideal mixtures do not split.
  - Derivatives match finite differences to 1e-3.
  - Held-out 2-sigma coverage for butanol-water goes from 78 % to 90 % (nested 90 %).
- Fixed after review: the VLE nested coverage numbers were wrong. `fit_binary.py`
  matched held-out rows (grouped by study) to a study mask built in CSV order, so each
  study was scored on another study's rows. Study labels now travel with the held-out
  predictions (`Calibration.labels`, `nested_coverage`). The arrays are saved in the fit
  JSON so the metric can be recomputed without refits, and a test checks the matching
  with rows out of order. The LLE script grouped rows correctly, so its number did not
  change.
- Weak or not checked:
  - The LLE stability test starts trial phases near each pure component and at one more
    point. It is not a global minimization of the tangent-plane distance.
  - 90 % coverage is below the 95 % target. Some studies sit far from the rest, and one
    error term cannot cover that tail.
  - The nested check is the fast version: only sigma_delta is recalibrated without the
    scored study; the refits are reused.
  - 13 of the 17 studies give only one or two points, so leaving out a study is close to
    leaving out a point.
  - The vapor is not checked. Near 366 K at 1 atm the real system has three phases.

## 6. Column MESH convergence and balances

- Code: `units/column.py`. Wang-Henke initialization, then Newton on the full MESH system.
  A cached, jitted Jacobian is used.
- Checked on B1, from `benchmarks/results/`: residual 3e-13 (ChemSep parameters) and 6e-12
  (calibrated). Component balance 2e-14 kmol/h and energy balance 2e-13 to 3e-13 kW. All
  flows are positive. The run fails loudly if a check fails.
- Weak or not checked:
  - Only one column has been run: B1, ethanol-water, 30 stages.
  - In the B1 Monte Carlo, 1 of 200 samples did not converge.
  - No column handles a second liquid phase.
  - No Aspen Plus or DWSIM reference values exist yet.

## 7. Provenance and licensing of data

- ThermoML: the NIST TRC ThermoML Archive is listed on data.gov with "public" access and
  the NIST open license (https://www.nist.gov/open/license). NIST states that the files
  are available "with permission of the journal publishers", and asks users to cite the
  archive (doi:10.18434/mds2-2422) and the papers. The repository ships measured values
  copied from those files, cites every paper by DOI in `data/vle/README.md` and
  `data/lle/README.md`, and pins each CSV by SHA-256.
- Not checked: whether redistributing the extracted values in an Apache-2.0 repository
  needs anything beyond citation. This needs a human, ideally someone who can read the
  publishers' terms. Numerical data are generally treated as facts, but that is not
  legal advice.
- ChemSep NRTL and PR parameters: loaded at run time from the optional `thermo` package
  (MIT). They are not copied into this repository. A code comment said the ChemSep tables
  are under the Artistic License 2.0. I could not confirm that from `thermo`'s
  documentation, so the comment now says the license is unverified.
- CoolProp is used only to derive the sigma tables, through scripts. Its output (deviation
  statistics) is shipped, not CoolProp code.

## 8. Behavior outside fitted ranges

- Checked: outside a DIPPR-101 range, vapor pressure sigma widens to 5 %, the source
  becomes PREDICTED, and a warning is given. Above Tc, a warning is given.
- Fixed after review: the column used to propagate the raw parameters. It now applies
  the same widening over its whole temperature range (feed and all stages), including
  the DIPPR-106 heat of vaporization range. It returns the warnings, and with
  `strict=True` it raises instead. Tests: B1 gives no warnings; with an artificially
  narrow water vapor pressure range, the column warns, gives the same solution with wider
  sigma, and fails in strict mode.
- Not handled:
  - Fitted NRTL parameters carry no temperature range, so using them outside the data
    (ethanol-water VLE 307 to 373 K, methanol-water 314 to 373 K, butanol-water LLE 288 to
    366 K) gives no warning. This is the most important gap
    in this area.
  - The calibrated error term was sized inside the data range only.
  - There are no pressure-range checks for gamma-phi at high pressure (ideal gas is
    assumed).
