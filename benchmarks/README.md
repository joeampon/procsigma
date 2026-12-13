# Procsigma benchmark specifications

Five benchmark **specifications**. They are not runnable benchmarks yet: there are no Aspen or
DWSIM input files, reference results, runners or comparisons. Once those exist, every release will
be checked against them. Together they exercise each layer of the simulator: activity models,
equations of state, three-phase flash, columns, reactors, recycles and design specs.

| ID | Flowsheet | Main thing it tests | Property method |
| --- | --- | --- | --- |
| B1 | Ethanol-water distillation | Rigorous column near an azeotrope | NRTL |
| B2 | n-Butanol-water decanter and two strippers | VLLE, three-phase flash, two recycles | NRTL (VLLE set) |
| B3 | Methanol synthesis loop | High-pressure EOS, kinetic PFR, recycle with purge | SRK, then PR |
| B4 | Steam methane reforming with shift | Gibbs minimization, equilibrium reactors | Peng-Robinson |
| B5 | Propane refrigeration cycle | Closed loop, compressor and valve, design spec | PR, then CoolProp |

Specs are in [`specs/`](specs). Each spec has a `status` and a `draft_values` list. A spec is
`draft` until every value is physically determined; B3's kinetics and catalyst loading and B2's
VLLE parameter set are the main open items.

## Pinned parameters

Tolerances alone cannot make a benchmark reproducible, because parameter sets and solver versions
change. Each spec's `parameters` block therefore pins:

- `shared_set`: a parameter file in `params/` plus its SHA-256. The test suite fails if the file
  changes without the hash being updated. `sha256: null` means the file is not written yet.
- `references`: the published source of every parameter set and kinetic model.
- `reference_tools`: the exact Aspen Plus and DWSIM versions the reference results come from.

## How each benchmark is run

Each benchmark is run twice, because a mismatch can come from the solver or from the data.

1. **Shared parameters (solver test).** The same binary and pure-component parameters are typed
   into Aspen Plus, DWSIM and Procsigma. Any difference beyond the tolerance is a solver or model bug.
2. **Native defaults (data test).** Each tool uses its own built-in data. Differences here measure
   how much the open data and ML predictions move the answer, and Procsigma reports its uncertainty
   band next to the Aspen value.

## What gets published

For each benchmark we publish the input files (Aspen `.bkp`, DWSIM `.dwxmz`, Procsigma script), the
compared numbers, and the differences. We do not publish Aspen's databank values.

## B1 against DWSIM

B1 has a DWSIM 9.0.5 reference run, solver test and data test, with the scripts, flowsheet files
and a comparison table against Procsigma's error bars: see [`dwsim/README.md`](dwsim/README.md).
With the same data, DWSIM and Procsigma agree to 0.07 kW in both duties once a DWSIM 9.0.5
excess-enthalpy bug is corrected. The other four benchmarks are still specifications only.

## Why not amine CO2 capture yet

Electrolyte, rate-based absorber models are the hardest case in process simulation. They become
benchmark B6 in phase 3, once the core passes these five.
