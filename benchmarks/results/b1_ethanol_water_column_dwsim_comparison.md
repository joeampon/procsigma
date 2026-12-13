# B1 (ethanol-water column): DWSIM against Procsigma

DWSIM version 9.0.5.0 (10/02/2025 23:49:46) (dwsim_9.0.5-amd64.7z from sourceforge.net/projects/dwsim (SHA-1 ba6f37e47d532fb8018645635a78beb7cf3ea8fb), .NET 8.0 runtime), solved headless by benchmarks/dwsim/b1_dwsim.py. Procsigma numbers are value ± one sigma; each DWSIM cell gives DWSIM's value and, in brackets, z = (DWSIM - Procsigma) / sigma. Bold z is outside Procsigma's one-sigma bar.

## Runs

| Case | Solver | Stages | Start | Result | Seconds | Ethanol balance kmol/h | Energy balance kW |
|---|---|---|---|---|---|---|---|
| shared_hE_fixed | Napthali-Sandholm (Simultaneous Correction) | 30 (feed 20) | Procsigma solution | converged | 5.5 | 1.5e-12 | 2.2e-10 |
| native | Napthali-Sandholm (Simultaneous Correction) | 30 (feed 20) | shared_hE_fixed solution | converged | 32.2 | -2.3e-11 | -2.8e-07 |
| shared | Napthali-Sandholm (Simultaneous Correction) | 30 (feed 20) | Procsigma solution | converged | 9.7 | 8.9e-12 | -1.5e-06 |
| native | Wang-Henke (Bubble Point) | 30 (feed 20) | CMO profile | did not converge | 48.9 |  |  |
| shared_hE_fixed | Napthali-Sandholm (Simultaneous Correction) | 12 (feed 8) | Procsigma solution | converged | 1.5 | 1.5e-11 | -7.8e-11 |
| native | Napthali-Sandholm (Simultaneous Correction) | 12 (feed 8) | shared_hE_fixed solution | converged | 2.4 | 4.2e-12 | 7.5e-07 |
| shared | Napthali-Sandholm (Simultaneous Correction) | 12 (feed 8) | Procsigma solution | converged | 2.3 | 4.0e-15 | 1.2e-08 |
| shared | Wang-Henke (Bubble Point) | 12 (feed 8) | CMO profile | converged | 1.0 | -6.5e-04 | 9.3e-11 |
| shared_hE_fixed | Wang-Henke (Bubble Point) | 12 (feed 8) | CMO profile | converged | 1.0 | -5.2e-04 | 9.3e-11 |
| native | Wang-Henke (Bubble Point) | 12 (feed 8) | CMO profile | converged | 1.4 | 5.3e-04 | 8.5e-11 |

## B1 spec, Procsigma this commit (c45c6da), shared parameters

| | Procsigma shared parameters | DWSIM, shared data, as shipped | DWSIM, shared data, excess enthalpy fixed | DWSIM, its own data |
|---|---|---|---|---|
| xD | 0.84119 ± 0.01554 | 0.84123 (+0.00) | 0.84119 (-0.00) | 0.83686 (-0.28) |
| xB | 0.00839 ± 0.00192 | 0.00839 (-0.00) | 0.00839 (+0.00) | 0.00893 (+0.28) |
| Qc kW | 479.28 ± 4.42 | 476.21 (-0.70) | 479.21 (-0.02) | 480.04 (+0.17) |
| Qr kW | 489.30 ± 4.47 | 472.67 (**-3.72**) | 489.23 (-0.01) | 492.95 (+0.82) |

- Stage temperatures, DWSIM, shared data, as shipped: largest gap +0.024 K on stage 29; largest z +0.02 on stage 20; 0 of 30 stages outside the one-sigma bar.
- Stage temperatures, DWSIM, shared data, excess enthalpy fixed: largest gap +0.000 K on stage 28; largest z +0.00 on stage 27; 0 of 30 stages outside the one-sigma bar.
- Stage temperatures, DWSIM, its own data: largest gap +0.244 K on stage 27; largest z +0.63 on stage 1; 0 of 30 stages outside the one-sigma bar.

## B1 spec, Procsigma this commit (c45c6da), calibrated

| | Procsigma calibrated | DWSIM, shared data, as shipped | DWSIM, shared data, excess enthalpy fixed | DWSIM, its own data |
|---|---|---|---|---|
| xD | 0.83974 ± 0.04577 | 0.84123 (+0.03) | 0.84119 (+0.03) | 0.83686 (-0.06) |
| xB | 0.00857 ± 0.00566 | 0.00839 (-0.03) | 0.00839 (-0.03) | 0.00893 (+0.06) |
| Qc kW | 485.27 ± 5.14 | 476.21 (**-1.76**) | 479.21 (**-1.18**) | 480.04 (**-1.02**) |
| Qr kW | 502.57 ± 5.50 | 472.67 (**-5.44**) | 489.23 (**-2.43**) | 492.95 (**-1.75**) |

- Stage temperatures, DWSIM, shared data, as shipped: largest gap +0.166 K on stage 29; largest z -0.09 on stage 1; 0 of 30 stages outside the one-sigma bar.
- Stage temperatures, DWSIM, shared data, excess enthalpy fixed: largest gap +0.155 K on stage 28; largest z -0.09 on stage 1; 0 of 30 stages outside the one-sigma bar.
- Stage temperatures, DWSIM, its own data: largest gap +0.364 K on stage 27; largest z +0.22 on stage 1; 0 of 30 stages outside the one-sigma bar.

## B1 spec, Procsigma c98f319, before PR 6, shared parameters

| | Procsigma shared parameters | DWSIM, its own data |
|---|---|---|
| xD | 0.84488 ± 0.01468 | 0.83686 (-0.55) |
| xB | 0.00794 ± 0.00181 | 0.00893 (+0.55) |
| Qc kW | 479.03 ± 14.92 | 480.04 (+0.07) |
| Qr kW | 489.07 ± 14.89 | 492.95 (+0.26) |

- Stage temperatures, DWSIM, its own data: largest gap -0.320 K on stage 29; largest z +1.74 on stage 1; 15 of 30 stages outside the one-sigma bar.

## B1 spec, Procsigma c98f319, before PR 6, calibrated

| | Procsigma calibrated | DWSIM, its own data |
|---|---|---|
| xD | 0.84962 ± 0.04436 | 0.83686 (-0.29) |
| xB | 0.00735 ± 0.00548 | 0.00893 (+0.29) |
| Qc kW | 483.10 ± 15.16 | 480.04 (-0.20) |
| Qr kW | 498.44 ± 15.29 | 492.95 (-0.36) |

- Stage temperatures, DWSIM, its own data: largest gap -0.669 K on stage 29; largest z +0.31 on stage 1; 0 of 30 stages outside the one-sigma bar.

## Monte Carlo next to the linear bar, Procsigma this commit (c45c6da), shared

From b1_ethanol_water_column_mc_shared.json (200 samples, 0 failed). DWSIM is the native case; "in 95 %" is whether it falls inside the Monte Carlo 2.5 to 97.5 % interval.

| | Linear value ± sigma | Monte Carlo std / linear sigma | Monte Carlo 95 % interval | DWSIM, its own data | In 95 % |
|---|---|---|---|---|---|
| xD | 0.84119 ± 0.01554 | 0.99 | 0.81227 to 0.86892 | 0.83686 | yes |
| xB | 0.00839 ± 0.00192 | 0.99 | 0.00496 to 0.01197 | 0.00893 | yes |
| Qc kW | 479.28 ± 4.42 | 1.01 | 470.32 to 487.81 | 480.04 | yes |
| Qr kW | 489.30 ± 4.47 | 1.01 | 480.08 to 498.03 | 492.95 | yes |

## Monte Carlo next to the linear bar, Procsigma this commit (c45c6da), calibrated

From b1_ethanol_water_column_mc_calibrated.json (200 samples, 1 failed). DWSIM is the native case; "in 95 %" is whether it falls inside the Monte Carlo 2.5 to 97.5 % interval.

| | Linear value ± sigma | Monte Carlo std / linear sigma | Monte Carlo 95 % interval | DWSIM, its own data | In 95 % |
|---|---|---|---|---|---|
| xD | 0.83974 ± 0.04577 | 0.98 | 0.73715 to 0.90900 | 0.83686 | yes |
| xB | 0.00857 ± 0.00566 | 0.98 | 0.00001 to 0.02125 | 0.00893 | yes |
| Qc kW | 485.27 ± 5.14 | 0.98 | 474.15 to 493.99 | 480.04 | yes |
| Qr kW | 502.57 ± 5.50 | 0.98 | 490.95 to 511.42 | 492.95 | yes |

## 12-stage variant (feed on 8), both DWSIM solvers, Procsigma c45c6da shared parameters

| | Procsigma shared | shared_hE_fixed, Napthali-Sandholm, from procsigma | native, Napthali-Sandholm, from shared_hE_fixed | shared, Napthali-Sandholm, from procsigma | shared, Wang-Henke, from cmo | shared_hE_fixed, Wang-Henke, from cmo | native, Wang-Henke, from cmo |
|---|---|---|---|---|---|---|---|
| xD | 0.79430 ± 0.00960 | 0.79430 (-0.00) | 0.79034 (-0.41) | 0.79428 (-0.00) | 0.79428 (-0.00) | 0.79430 (+0.00) | 0.79034 (-0.41) |
| xB | 0.01419 ± 0.00119 | 0.01419 (+0.00) | 0.01468 (+0.41) | 0.01419 (+0.00) | 0.01420 (+0.01) | 0.01419 (+0.00) | 0.01467 (+0.41) |
| Qc kW | 480.09 ± 4.19 | 480.02 (-0.02) | 481.87 (+0.42) | 476.52 (-0.85) | 476.52 (-0.85) | 480.02 (-0.02) | 481.87 (+0.42) |
| Qr kW | 488.56 ± 4.23 | 488.49 (-0.02) | 492.96 (**+1.04**) | 473.74 (**-3.50**) | 473.74 (**-3.50**) | 488.49 (-0.02) | 492.96 (**+1.04**) |

