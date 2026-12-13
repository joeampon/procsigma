# Pinned parameter sets

One YAML file per benchmark, holding every parameter used in the shared-parameter (solver test)
run, each with its value, uncertainty and published reference. Each file's SHA-256 is recorded in
its spec under `parameters.shared_set.sha256`, so a silent change fails the tests.

| File | Benchmark | Sources |
| --- | --- | --- |
| `b1_ethanol_water_column.yaml` | B1 | ChemSep NRTL (via `thermo`), DIPPR-101 vapor pressures fitted by Procsigma to CoolProp reference EOS |

Never copy values from Aspen databanks or the Dortmund Data Bank into this folder. See
[`docs/data-licenses.md`](../../docs/data-licenses.md) for the terms of the sources used.
