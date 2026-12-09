# Procsigma benchmarks

Five flowsheets that every release must reproduce against Aspen Plus and DWSIM. Together they
exercise each layer of the simulator: activity models, equations of state, three-phase flash,
columns, reactors, recycles and design specs.

| ID | Flowsheet | Main thing it tests | Property method |
| --- | --- | --- | --- |
| B1 | Ethanol-water distillation | Rigorous column near an azeotrope | NRTL |
| B2 | n-Butanol-water decanter and two strippers | VLLE, three-phase flash, two recycles | NRTL (VLLE set) |
| B3 | Methanol synthesis loop | High-pressure EOS, kinetic PFR, recycle with purge | SRK, then PR |
| B4 | Steam methane reforming with shift | Gibbs minimization, equilibrium reactors | Peng-Robinson |
| B5 | Propane refrigeration cycle | Closed loop, compressor and valve, design spec | PR, then CoolProp |

Specs are in [`specs/`](specs). Values marked "draft" are set when the Aspen reference case is built.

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

## Why not amine CO2 capture yet

Electrolyte, rate-based absorber models are the hardest case in process simulation. They become
benchmark B6 in phase 3, once the core passes these five.
