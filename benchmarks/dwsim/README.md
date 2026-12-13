# B1 in DWSIM

Benchmark B1 (ethanol-water column, 30 stages, feed on 20, reflux ratio 3, bottoms 89 kmol/h)
solved in DWSIM 9.0.5.0 for Linux, headless from Python, and compared with Procsigma's B1 results
and error bars.

Results: [`../results/b1_ethanol_water_column_dwsim_comparison.md`](../results/b1_ethanol_water_column_dwsim_comparison.md)
(the table), [`../results/b1_ethanol_water_column_dwsim.json`](../results/b1_ethanol_water_column_dwsim.json)
(every DWSIM run, with its property package, solver, start, balances and stage temperatures).

## What was compared

| Procsigma | Commit | File |
| --- | --- | --- |
| main, with PR 6's open pure-component data | c45c6da (PR 6 merged; same results as 83f42c6) | `../results/b1_ethanol_water_column_procsigma.json` |
| main before PR 6 | c98f319 | `procsigma_c98f319.json`, that commit's results file |

The DWSIM runs use the data of c45c6da, so against c98f319 the table shows only the native case,
which does not depend on Procsigma's data. The solver test with c98f319's data was run before
PR 6 merged and gave the same agreement, 0.07 kW in both duties; that run is
[`b1_dwsim_run_c98f319.json`](b1_dwsim_run_c98f319.json).

DWSIM is run in three property cases:

- **shared** (solver test, DWSIM as shipped). DWSIM gets the data Procsigma uses: NRTL b_ij and
  alpha and the DIPPR-101 vapor pressure from `../params/b1_ethanol_water_column.yaml` (checksum
  checked against the spec), and the ideal-gas Cp and DIPPR-106 heat of vaporization of
  `procsigma.props.Component`. Liquid enthalpy uses DWSIM's "Excess" mode, vapor is ideal, no
  Poynting factor. Procsigma's b_ij times 1.98721 is DWSIM's A_ij.
- **shared_hE_fixed** (the clean solver test). As shared, with DWSIM's liquid enthalpy replaced from
  Python by the same formula with the correct d(ln gamma)/dT. See the bug below.
- **native** (data test). DWSIM's own NRTL package defaults: ChemSep pure-component data,
  Lee-Kesler enthalpies, Poynting factor on, and its built-in NRTL pair for ethanol-water (the same
  ChemSep values Procsigma uses).

`b1_property_check.py` prints DWSIM's vapor pressure, activity coefficients and enthalpies next to
Procsigma's for the shared case ([output](../results/b1_ethanol_water_column_dwsim_property_check.txt)). Vapor pressure, gamma and vapor enthalpy agree exactly. Liquid
enthalpy as shipped is 90 to 580 J/mol too high; with the fix the remainder is 1.9 to 5.5 J/mol,
which is DWSIM's P·v term in the liquid enthalpy.

## A DWSIM 9.0.5 bug to know about

In DWSIM 9.0.5 the NRTL temperature derivative used for the excess enthalpy (`DLNGAMMA_DT` in
`NRTL.vb`) differentiates gamma instead of ln gamma, so the excess enthalpy is too large by roughly
a factor of gamma. At the B1 spec this moves the reboiler duty by -16.6 kW and the condenser duty
by -3.0 kW (shared against shared_hE_fixed). That is 3.7 sigma on main's reboiler bar (and 1.1
sigma on c98f319's wider one). Anyone checking Procsigma against DWSIM with "Excess" liquid enthalpy will see a
false failure unless they correct it. The fix in `b1_dwsim.py` is Python code, so it cannot be
saved in a `.dwxmz` file; that is why there is no `b1_shared_hE_fixed.dwxmz`.

## Solvers and starts

- The B1 spec is solved with DWSIM's Naphtali-Sandholm solver. Its Wang-Henke solver does not
  converge it (the failed attempt is in the results file). In tests, its temperature error fell to
  about 0.03 at the second iteration and then oscillated.
- From DWSIM's own default start (no estimates), Wang-Henke fails after 46 s and
  Naphtali-Sandholm had produced no answer after 15 minutes, when the test was stopped.
- Naphtali-Sandholm is sensitive to its start at 30 stages. With c98f319's data, the native case
  converged from Procsigma's constant-molar-overflow start in 43 s. With c45c6da's data that start
  moves 2 K at the reboiler, and neither it nor Procsigma's converged profile brought the native
  case to an answer within several minutes. Native started from the shared solution had not
  converged after 7 minutes either, and shared started from the shared_hE_fixed solution failed
  after 10.
- So the runs chain (`plan()`): shared_hE_fixed and shared start from Procsigma's converged profile
  and converge in seconds; native starts from the shared_hE_fixed solution.
- The native answer does not depend on the start. [`b1_dwsim_run_c98f319.json`](b1_dwsim_run_c98f319.json)
  is the earlier run with c98f319's data, where native converged from the constant-molar-overflow
  start and from the shared_hE_fixed solution. The two answers agree to about 1e-8 in mole
  fraction and 1e-6 kW in duty, and match this run's native answer to every printed digit.
- Wang-Henke runs start from the constant-molar-overflow profile.
- `MAXIT = 50`. Naphtali-Sandholm first runs Wang-Henke internally with the same limit. With 100,
  the native run produced nothing in 8 minutes; the likely cause is that pre-pass diverging and
  spoiling the start, but this was not traced in DWSIM's code.
- `SetInitialMolarCompositionEstimates` appends to the existing lists, so `set_estimates()` clears
  them first. Without that the first half of the estimates are zeros and the solver hangs.
- Tolerance 1e-5. Wang-Henke tests (temperature error + vapor flow error) < tol x stages / 100;
  Naphtali-Sandholm tests the sum of squared discrepancies < tol. Every converged run reports its
  ethanol and energy balances; Naphtali-Sandholm closes both to about 1e-7 or better, Wang-Henke to
  about 1e-3 kmol/h ethanol.
- A 12-stage variant (feed on 8), where both DWSIM solvers converge, checks them against each
  other and against Procsigma solved at the same spec.

## Running it

DWSIM 9 for Linux runs on .NET 8. On Ubuntu 24.04:

```bash
sudo apt-get install dotnet-runtime-8.0 p7zip-full
# dwsim_9.0.5-amd64.7z from https://sourceforge.net/projects/dwsim/ (SHA-1 ba6f37e47d532fb8018645635a78beb7cf3ea8fb)
sudo mkdir -p /opt/dwsim && sudo 7z x dwsim_9.0.5-amd64.7z -o/opt/dwsim
pip install pythonnet==3.2.1 -e '.[dev]'
```

```bash
python benchmarks/dwsim/b1_dwsim.py            # about 5 minutes; --quick for the B1 spec only
python benchmarks/dwsim/b1_property_check.py
python benchmarks/dwsim/compare_b1.py --procsigma "c98f319, before PR 6=benchmarks/dwsim/procsigma_c98f319.json"
```

`--dwsim-dir` (or `DWSIM_DIR`) points at the folder holding `DWSIM.UI.Desktop.runtimeconfig.json`.
`b1_native.dwxmz` and `b1_shared.dwxmz` open in the DWSIM desktop app.
