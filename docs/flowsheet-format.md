# Flowsheet file format (`procsigma-flowsheet`, version 1)

A flowsheet file is UTF-8 JSON with LF line endings. `procsigma.flowsheet.Flowsheet.load`
reads it and checks it; `save` writes it in the canonical layout (2-space indent, keys in the
order below, final newline), so a file that is loaded and saved again comes back byte for byte.
`Flowsheet.sha256()` is the checksum of that canonical text, for pinning a benchmark flowsheet.

This format describes a flowsheet. Procsigma cannot solve one yet: there is no recycle solver,
and the decanter, stripper, mixer and heater models are still to be written. The visual editor,
when it comes, will read and write this format and keep its drawing in an `x-editor` key.

## Top level

| Key | Required | Meaning |
| --- | --- | --- |
| `format` | yes | Always `"procsigma-flowsheet"` |
| `version` | yes | Always `1`. A reader refuses other versions instead of guessing. |
| `name` | yes | Free text |
| `components` | yes | Component names as `procsigma.props.Component.from_name` takes them. Order matters: matrices and compositions follow it. |
| `property_package` | yes | See below |
| `units` | yes | Object: unit id -> unit |
| `streams` | yes | Object: stream id -> stream |
| `notes` | no | Free text, kept as is |
| `x-...` | no | Any key starting with `x-` is kept as is and never interpreted |

Any other key is an error, so a misspelled key cannot be silently ignored, and so is a key
written twice in the same object (for example two streams with the same id). Ids cannot contain
dots or start or end with spaces.

`notes` and `x-...` keys may appear, and are kept on save, in these objects: the top level, the
property package and its `parameters`, each unit, each stream, and each `feed` and `guess`. They
are refused inside a unit's `params` and inside a number object (`{"value": ...}`), because
neither has a place to keep them.

## Numbers and units

Units are fixed and part of each key's name: `T_K` (kelvin), `P_Pa` (pascal), `flow_kmol_h`
(kmol/h), `duty_kW` (kW), mole fractions. A number is written either plain (`101325.0`, taken as
exact) or as a Value object:

```json
{"value": 0.30, "sigma": 0.005, "source": "MEASURED", "ref": "feed analysis 12 Dec"}
```

`source` is one of `MEASURED`, `CORRELATED`, `FITTED`, `PREDICTED`, `ASSUMED`
(default `ASSUMED`), as in `procsigma.Value`.

## Property package

```json
{"method": "nrtl", "parameters": {"source": "calibrated", "system": "butanol_water",
 "kind": "vle_lle"}, "vapor": "ideal gas"}
```

`method` is `ideal`, `nrtl` or `pr`. `parameters.source` is one of:

| Source | Keys | Meaning |
| --- | --- | --- |
| `chemsep` | none | ChemSep tables shipped with the optional `thermo` package |
| `calibrated` | `system`, optional `kind` (`vle`, `lle`, `vle_lle`) and `target` (`rms`, `coverage95`) | A fit shipped in `procsigma/data/nrtl_fits`, with its covariance and model-error term |
| `inline` | `nrtl_b`, `nrtl_alpha`, optional `nrtl_a`, `ref` | n x n matrices in the file itself |
| `file` | `path`, `sha256` | A pinned parameter file (relative to the repository root), checked by SHA-256 |

`vapor` is free text for now; the only vapor model with activity methods is the ideal gas.

## Units

Each unit is `{"type": ..., "params": {...}}`. Ports are named; an inlet written `in*` takes any
number of streams named `in1`, `in2`, and so on. Every listed port must be connected.

| Type | Inlets | Outlets | Required params | Optional params |
| --- | --- | --- | --- | --- |
| `mixer` | `in*` | `out` | | `P_Pa` |
| `heater` | `in` | `out` | `P_Pa` and exactly one of `T_K`, `duty_kW`, `vapor_fraction` | |
| `flash` | `in*` | `vapor`, `liquid` | `T_K`, `P_Pa` | |
| `decanter` | `in*` | `liquid_I`, `liquid_II` | `T_K`, `P_Pa` | |
| `three_phase_flash` | `in*` | `vapor`, `liquid_I`, `liquid_II` | `T_K`, `P_Pa` | |
| `column` | `feed` | `distillate`, `bottoms` | `stages`, `feed_stage`, `P_Pa`, `reflux_ratio`, `distillate_kmol_h` | `condenser` |
| `stripper` | `feed` (top) | `overhead`, `bottoms` | `stages`, `P_Pa`, `bottoms_component`, `bottoms_mole_fraction` | |

`liquid_I` is the liquid richer in the first component, as in `PropertyPackage.lle_TP`.
Column stages follow Aspen RadFrac numbering (stage 1 is the condenser).

## Streams

```json
"F1":  {"from": null, "to": "D1.in1", "feed": {"flow_kmol_h": 100.0,
        "mole_fractions": {"1-butanol": 0.3, "water": 0.7}, "P_Pa": 101325.0,
        "vapor_fraction": 0.0}},
"ORG": {"from": "D1.liquid_I", "to": "C1.feed"},
"BUOH": {"from": "C1.bottoms", "to": null}
```

`from` and `to` are `"UNIT.port"` or `null`. A stream with `from: null` enters the flowsheet and
needs `feed`: flow, every component's mole fraction (summing to 1), `P_Pa`, and exactly one of
`T_K` and `vapor_fraction`. A stream with `to: null` is a product. Any internal stream may carry a
`guess` with the same fields as `feed`, used as the starting value if it becomes a tear stream.

## Structure helpers

- `recycles()` lists each recycle loop as the stream ids around it.
- `tear_streams()` picks a small set of streams that breaks every loop (greedy; streams with a
  `guess` win ties). For B2 it returns the single stream that returns condensed overheads to the
  decanter.

## Changing the format

A change that an old reader would misread raises `version`. Adding a unit type or an optional key
does not, because old readers reject unknown keys and types loudly instead of misreading them.

Examples: [`benchmarks/flowsheets/`](../benchmarks/flowsheets).
