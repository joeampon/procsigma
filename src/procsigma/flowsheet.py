"""Flowsheet description and its save/load format (JSON, ``procsigma-flowsheet`` version 1).

A flowsheet is components, a property method, unit operations and the streams that join
them. This module only describes, checks, saves and loads flowsheets. It does not solve
them: there is no recycle solver yet, and only the column and the phase calculations exist
as unit models (``procsigma.units``, ``procsigma.props``).

File layout (see docs/flowsheet-format.md for the full reference)::

    {
      "format": "procsigma-flowsheet",
      "version": 1,
      "name": "...",
      "components": ["1-butanol", "water"],
      "property_package": {"method": "nrtl", "parameters": {"source": "chemsep"}},
      "units": {"D1": {"type": "decanter", "params": {"T_K": 313.15, "P_Pa": 101325}}},
      "streams": {"F1": {"from": null, "to": "D1.in", "feed": {...}}, ...}
    }

Units inside the file are fixed and part of each key's name: K, Pa, kmol/h, kW. Any number
may be written as a plain number (exact) or as a Value object
``{"value": 0.3, "sigma": 0.01, "source": "MEASURED", "ref": "..."}``.
Keys starting with ``x-`` and the key ``notes`` are kept as they are and never interpreted,
for tools and people to add their own information, in every object except a unit's
``params`` and a number object, where they are refused. Any other unknown key, and any key
written twice in one object, is an error, so a typo cannot be silently ignored.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from procsigma.value import Source, Value

FORMAT = "procsigma-flowsheet"
VERSION = 1

# Unit types: inlet ports, outlet ports, required and optional parameters (name -> kind).
# An inlet name ending in "*" accepts any number of streams named "<prefix>1", "<prefix>2", ...
UNIT_TYPES: dict[str, dict[str, Any]] = {
    "mixer": {"in": ["in*"], "out": ["out"], "required": {}, "optional": {"P_Pa": "number"}},
    "heater": {"in": ["in"], "out": ["out"], "required": {"P_Pa": "number"},
               "one_of": ["T_K", "duty_kW", "vapor_fraction"],
               "optional": {"T_K": "number", "duty_kW": "number", "vapor_fraction": "number"}},
    "flash": {"in": ["in*"], "out": ["vapor", "liquid"],
              "required": {"T_K": "number", "P_Pa": "number"}, "optional": {}},
    "decanter": {"in": ["in*"], "out": ["liquid_I", "liquid_II"],
                 "required": {"T_K": "number", "P_Pa": "number"}, "optional": {}},
    "three_phase_flash": {"in": ["in*"], "out": ["vapor", "liquid_I", "liquid_II"],
                          "required": {"T_K": "number", "P_Pa": "number"}, "optional": {}},
    "column": {"in": ["feed"], "out": ["distillate", "bottoms"],
               "required": {"stages": "int", "feed_stage": "int", "P_Pa": "number",
                            "reflux_ratio": "number", "distillate_kmol_h": "number"},
               "optional": {"condenser": "str"}},
    "stripper": {"in": ["feed"], "out": ["overhead", "bottoms"],
                 "required": {"stages": "int", "P_Pa": "number", "bottoms_component": "str",
                              "bottoms_mole_fraction": "number"},
                 "optional": {}},
}

PARAMETER_SOURCES = {"chemsep", "calibrated", "inline", "file"}
METHODS = {"ideal", "nrtl", "pr"}
_FREE_KEYS = ("notes",)


class FlowsheetError(ValueError):
    """A flowsheet file or object is not valid. The message names the offending key."""


# ---------------------------------------------------------------- numbers


def number_to_json(v: float | Value) -> float | dict:
    if isinstance(v, Value):
        d: dict[str, Any] = {"value": v.value, "sigma": v.sigma, "source": v.source.name}
        if v.ref:
            d["ref"] = v.ref
        return d
    return float(v)


def number_from_json(d: Any, where: str) -> float | Value:
    if isinstance(d, bool):
        raise FlowsheetError(f"{where}: expected a number, got {d!r}")
    if isinstance(d, (int, float)):
        if not math.isfinite(d):
            raise FlowsheetError(f"{where}: number must be finite")
        return float(d)
    if isinstance(d, dict):
        # A number object has no room for notes or x- keys: Value cannot keep them, so
        # they are refused here rather than dropped on save.
        _check_keys(d, {"value", "sigma", "source", "ref"}, where, required={"value"},
                    free=False)
        try:
            src = Source[d.get("source", "ASSUMED")]
        except KeyError:
            raise FlowsheetError(f"{where}.source: one of {[s.name for s in Source]}") from None
        try:
            return Value(float(d["value"]), float(d.get("sigma", 0.0)), src, str(d.get("ref", "")))
        except (TypeError, ValueError) as err:
            raise FlowsheetError(f"{where}: {err}") from None
    raise FlowsheetError(f"{where}: expected a number or a Value object, got {d!r}")


def _mean(v: float | Value) -> float:
    return v.value if isinstance(v, Value) else float(v)


def _check_keys(d: dict, allowed: set, where: str, required: set = frozenset(),
                free: bool = True) -> None:
    """Refuse unknown keys. ``free``: also accept ``notes`` and ``x-`` keys, which the
    caller must then keep (see ``_extras``)."""
    if not isinstance(d, dict):
        raise FlowsheetError(f"{where}: expected an object")
    for k in d:
        is_free = k in _FREE_KEYS or str(k).startswith("x-")
        if k not in allowed and not (free and is_free):
            raise FlowsheetError(f"{where}: unknown key {k!r} (allowed: {sorted(allowed)})")
    missing = required - set(d)
    if missing:
        raise FlowsheetError(f"{where}: missing {sorted(missing)}")


def _extras(d: dict) -> dict:
    return {k: v for k, v in d.items() if k in _FREE_KEYS or str(k).startswith("x-")}


# ---------------------------------------------------------------- objects


@dataclass
class Feed:
    """Specification of a stream entering the flowsheet."""

    flow_kmol_h: float | Value
    mole_fractions: dict[str, float | Value]
    P_Pa: float | Value
    T_K: float | Value | None = None
    vapor_fraction: float | Value | None = None
    extras: dict = field(default_factory=dict)  # notes and x- keys, kept as they are

    def to_json(self) -> dict:
        d: dict[str, Any] = {"flow_kmol_h": number_to_json(self.flow_kmol_h),
                             "mole_fractions": {k: number_to_json(v)
                                                for k, v in self.mole_fractions.items()},
                             "P_Pa": number_to_json(self.P_Pa)}
        if self.T_K is not None:
            d["T_K"] = number_to_json(self.T_K)
        if self.vapor_fraction is not None:
            d["vapor_fraction"] = number_to_json(self.vapor_fraction)
        d.update(self.extras)
        return d

    @classmethod
    def from_json(cls, d: dict, where: str) -> Feed:
        _check_keys(d, {"flow_kmol_h", "mole_fractions", "P_Pa", "T_K", "vapor_fraction"}, where,
                    required={"flow_kmol_h", "mole_fractions", "P_Pa"})
        if not isinstance(d["mole_fractions"], dict):
            raise FlowsheetError(f"{where}.mole_fractions: expected an object")
        return cls(
            number_from_json(d["flow_kmol_h"], f"{where}.flow_kmol_h"),
            {k: number_from_json(v, f"{where}.mole_fractions.{k}")
             for k, v in d["mole_fractions"].items()},
            number_from_json(d["P_Pa"], f"{where}.P_Pa"),
            number_from_json(d["T_K"], f"{where}.T_K") if "T_K" in d else None,
            number_from_json(d["vapor_fraction"], f"{where}.vapor_fraction")
            if "vapor_fraction" in d else None,
            _extras(d),
        )


@dataclass
class Stream:
    """A stream from ``source`` ("UNIT.port", or None for a feed) to ``target``
    ("UNIT.port", or None for a product)."""

    source: str | None
    target: str | None
    feed: Feed | None = None
    guess: Feed | None = None  # starting values for a tear stream
    extras: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d: dict[str, Any] = {"from": self.source, "to": self.target}
        if self.feed is not None:
            d["feed"] = self.feed.to_json()
        if self.guess is not None:
            d["guess"] = self.guess.to_json()
        d.update(self.extras)
        return d


@dataclass
class Unit:
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    extras: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        t = UNIT_TYPES[self.type]
        kinds = {**t["required"], **t["optional"]}
        p = {k: number_to_json(v) if kinds.get(k) == "number" else v
             for k, v in self.params.items()}
        return {"type": self.type, "params": p, **self.extras}


@dataclass
class Flowsheet:
    name: str
    components: list[str]
    property_package: dict
    units: dict[str, Unit]
    streams: dict[str, Stream]
    extras: dict = field(default_factory=dict)

    # ------------------------------------------------------------ checks

    def validate(self) -> None:
        """Raise FlowsheetError on the first problem found. Called by load and save."""
        if not self.components or len(set(self.components)) != len(self.components):
            raise FlowsheetError("components: must be a non-empty list without repeats")
        _check_package(self.property_package, len(self.components))
        for uid, u in self.units.items():
            _check_id(uid, "units")
            _check_unit(uid, u, self.components)
        used: dict[str, str] = {}
        for sid, s in self.streams.items():
            _check_id(sid, "streams")
            where = f"streams.{sid}"
            if s.source is None and s.target is None:
                raise FlowsheetError(f"{where}: connects nothing (from and to are both null)")
            if s.source is None and s.feed is None:
                raise FlowsheetError(f"{where}: a stream entering the flowsheet needs 'feed'")
            if s.source is not None and s.feed is not None:
                raise FlowsheetError(f"{where}: 'feed' is only for streams with from = null")
            for end, side in ((s.source, "out"), (s.target, "in")):
                if end is None:
                    continue
                self._check_port(end, side, f"{where}.{'from' if side == 'out' else 'to'}")
                key = f"{side}:{end}"
                if key in used:
                    raise FlowsheetError(f"{where}: port {end} is already used by stream "
                                         f"{used[key]}")
                used[key] = sid
            for name, spec in (("feed", s.feed), ("guess", s.guess)):
                if spec is not None:
                    _check_feed(spec, self.components, f"{where}.{name}")
        for uid, u in self.units.items():
            t = UNIT_TYPES[u.type]
            for port in t["in"]:
                if port.endswith("*"):
                    if not any(k.startswith(f"in:{uid}.{port[:-1]}") for k in used):
                        raise FlowsheetError(f"units.{uid}: no inlet stream connected")
                elif f"in:{uid}.{port}" not in used:
                    raise FlowsheetError(f"units.{uid}: inlet port {port!r} is not connected")
            for port in t["out"]:
                if f"out:{uid}.{port}" not in used:
                    raise FlowsheetError(f"units.{uid}: outlet port {port!r} is not connected "
                                         "(connect it to a product stream with to = null)")

    def _check_port(self, end: str, side: str, where: str) -> None:
        if not isinstance(end, str) or end.count(".") != 1:
            raise FlowsheetError(f"{where}: expected 'UNIT.port', got {end!r}")
        uid, port = end.split(".")
        if uid not in self.units:
            raise FlowsheetError(f"{where}: no unit {uid!r}")
        ports = UNIT_TYPES[self.units[uid].type][side]
        ok = port in ports or any(p.endswith("*") and port.startswith(p[:-1])
                                  and port[len(p) - 1:].isdigit() for p in ports)
        if not ok:
            raise FlowsheetError(f"{where}: unit {uid} ({self.units[uid].type}) has no "
                                 f"{'outlet' if side == 'out' else 'inlet'} port {port!r}; "
                                 f"ports are {ports}")

    # ------------------------------------------------------------ structure

    def feeds(self) -> list[str]:
        return [sid for sid, s in self.streams.items() if s.source is None]

    def products(self) -> list[str]:
        return [sid for sid, s in self.streams.items() if s.target is None]

    def recycles(self) -> list[list[str]]:
        """Each recycle loop as the list of stream ids around it (simple cycles of the
        unit graph, found by depth-first search in a fixed order, each listed once)."""
        edges: dict[str, list[tuple[str, str]]] = {u: [] for u in self.units}
        for sid, s in sorted(self.streams.items()):
            if s.source and s.target:
                edges[s.source.split(".")[0]].append((s.target.split(".")[0], sid))
        cycles, seen = [], set()
        order = sorted(self.units)

        def dfs(start, node, path_units, path_streams):
            for nxt, sid in edges[node]:
                if nxt == start:
                    loop = path_streams + [sid]
                    key = frozenset(loop)
                    if key not in seen:
                        seen.add(key)
                        cycles.append(loop)
                elif nxt not in path_units and order.index(nxt) > order.index(start):
                    dfs(start, nxt, path_units | {nxt}, path_streams + [sid])

        for u in order:
            dfs(u, u, {u}, [])
        return cycles

    def tear_streams(self) -> list[str]:
        """A small set of streams that breaks every recycle loop (greedy: repeatedly take
        the stream in the most unbroken loops; ties go to a stream with a ``guess``, then
        to the first id). Not guaranteed minimal for large flowsheets."""
        loops = [set(c) for c in self.recycles()]
        tears: list[str] = []
        while loops:
            counts: dict[str, int] = {}
            for c in loops:
                for s in c:
                    counts[s] = counts.get(s, 0) + 1
            best = max(sorted(counts), key=lambda s: (counts[s],
                                                      self.streams[s].guess is not None))
            tears.append(best)
            loops = [c for c in loops if best not in c]
        return sorted(tears)

    # ------------------------------------------------------------ JSON

    def to_json(self) -> dict:
        self.validate()
        return {"format": FORMAT, "version": VERSION, "name": self.name,
                "components": list(self.components),
                "property_package": self.property_package,
                "units": {k: u.to_json() for k, u in self.units.items()},
                "streams": {k: s.to_json() for k, s in self.streams.items()},
                **self.extras}

    def dumps(self) -> str:
        """The canonical file text: 2-space indent, LF line ends, final newline."""
        return json.dumps(self.to_json(), indent=2, ensure_ascii=False) + "\n"

    def sha256(self) -> str:
        """Checksum of the canonical text, for pinning a benchmark flowsheet."""
        return hashlib.sha256(self.dumps().encode("utf-8")).hexdigest()

    def save(self, path) -> None:
        Path(path).write_bytes(self.dumps().encode("utf-8"))

    @classmethod
    def from_json(cls, d: dict) -> Flowsheet:
        if not isinstance(d, dict):
            raise FlowsheetError("top level: expected an object")
        if d.get("format") != FORMAT:
            raise FlowsheetError(f"format: expected {FORMAT!r}, got {d.get('format')!r}")
        v = d.get("version")
        if v != VERSION:
            raise FlowsheetError(f"version: this Procsigma reads version {VERSION}, file has {v!r}")
        _check_keys(d, {"format", "version", "name", "components", "property_package", "units",
                        "streams"}, "top level",
                    required={"name", "components", "property_package", "units", "streams"})
        if not isinstance(d["components"], list) or not all(isinstance(c, str)
                                                             for c in d["components"]):
            raise FlowsheetError("components: expected a list of names")
        units = {}
        for uid, ud in _obj(d["units"], "units").items():
            w = f"units.{uid}"
            _check_keys(ud, {"type", "params"}, w, required={"type"})
            if ud["type"] not in UNIT_TYPES:
                raise FlowsheetError(f"{w}.type: unknown unit type {ud['type']!r}; known types "
                                     f"are {sorted(UNIT_TYPES)}")
            t = UNIT_TYPES[ud["type"]]
            kinds = {**t["required"], **t["optional"]}
            params = {}
            for k, pv in _obj(ud.get("params", {}), f"{w}.params").items():
                kind = kinds.get(k)
                if kind == "number":
                    params[k] = number_from_json(pv, f"{w}.params.{k}")
                else:
                    params[k] = pv
            units[uid] = Unit(ud["type"], params, _extras(ud))
        streams = {}
        for sid, sd in _obj(d["streams"], "streams").items():
            w = f"streams.{sid}"
            _check_keys(sd, {"from", "to", "feed", "guess"}, w, required={"from", "to"})
            streams[sid] = Stream(
                sd["from"], sd["to"],
                Feed.from_json(sd["feed"], f"{w}.feed") if sd.get("feed") is not None else None,
                Feed.from_json(sd["guess"], f"{w}.guess") if sd.get("guess") is not None else None,
                _extras(sd))
        fs = cls(str(d["name"]), list(d["components"]), d["property_package"], units, streams,
                 _extras(d))
        fs.validate()
        return fs

    @classmethod
    def loads(cls, text: str) -> Flowsheet:
        try:
            d = json.loads(text, object_pairs_hook=_no_duplicate_keys)
        except json.JSONDecodeError as err:
            raise FlowsheetError(f"not valid JSON: {err}") from None
        return cls.from_json(d)

    @classmethod
    def load(cls, path) -> Flowsheet:
        return cls.loads(Path(path).read_bytes().decode("utf-8"))

    # ------------------------------------------------------------ property package

    def build_package(self, base_dir=None):
        """The ``PropertyPackage`` the file describes.

        ``chemsep`` and ``calibrated`` need the optional ``thermo`` package. A ``file``
        source is checked against its SHA-256 (relative to ``base_dir``) but cannot be
        built yet: reading the pinned parameter files comes with the benchmark runners."""
        from procsigma.props import PropertyPackage

        pp = self.property_package
        par = pp["parameters"]
        src = par["source"]
        if src == "chemsep":
            ctor = {"nrtl": PropertyPackage.nrtl, "pr": PropertyPackage.peng_robinson,
                    "ideal": PropertyPackage.ideal}[pp["method"]]
            return ctor(self.components)
        if src == "calibrated":
            from procsigma.data import calibrated

            pkg = calibrated(par["system"], par.get("kind", "vle"), par.get("target"))
            names = [c.name for c in pkg.components]
            if names != self.components:
                raise FlowsheetError(f"property_package: calibrated set is for {names}, "
                                     f"flowsheet has {self.components}")
            return pkg
        if src == "inline":
            if pp["method"] != "nrtl":
                raise FlowsheetError("property_package: inline parameters are NRTL only")
            return PropertyPackage.nrtl(self.components, b=par["nrtl_b"], alpha=par["nrtl_alpha"],
                                        a=par.get("nrtl_a"), ref=par.get("ref", "flowsheet file"))
        path = Path(base_dir or ".") / par["path"]
        got = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if got != par["sha256"]:
            raise FlowsheetError(f"property_package: {par['path']} has SHA-256 {got}, "
                                 f"file pins {par['sha256']}")
        raise NotImplementedError("building a package from a pinned parameter file comes with "
                                  "the benchmark runners")


# ---------------------------------------------------------------- checks


def _no_duplicate_keys(pairs):
    """JSON object hook: a key written twice (e.g. two streams with one id) is an error,
    not a silent overwrite by the last one."""
    d = {}
    for k, v in pairs:
        if k in d:
            raise FlowsheetError(f"key {k!r} appears more than once in the same object")
        d[k] = v
    return d


def _obj(d, where):
    if not isinstance(d, dict):
        raise FlowsheetError(f"{where}: expected an object")
    return d


def _check_id(i: str, where: str) -> None:
    if not isinstance(i, str) or not i or "." in i or i.strip() != i:
        raise FlowsheetError(f"{where}: invalid id {i!r} (non-empty, no dots or outer spaces)")


def _check_package(pp: dict, n: int) -> None:
    _check_keys(pp, {"method", "parameters", "vapor"}, "property_package",
                required={"method", "parameters"})
    if pp["method"] not in METHODS:
        raise FlowsheetError(f"property_package.method: one of {sorted(METHODS)}")
    par = pp["parameters"]
    w = "property_package.parameters"
    _check_keys(par, {"source", "system", "kind", "target", "path", "sha256", "nrtl_a", "nrtl_b",
                      "nrtl_alpha", "ref"}, w, required={"source"})
    src = par["source"]
    if src not in PARAMETER_SOURCES:
        raise FlowsheetError(f"{w}.source: one of {sorted(PARAMETER_SOURCES)}")
    need = {"calibrated": {"system"}, "file": {"path", "sha256"},
            "inline": {"nrtl_b", "nrtl_alpha"}}.get(src, set())
    missing = need - set(par)
    if missing:
        raise FlowsheetError(f"{w}: source {src!r} needs {sorted(missing)}")
    if src == "inline":
        for k in ("nrtl_a", "nrtl_b", "nrtl_alpha"):
            m = par.get(k)
            if m is None:
                continue
            if (not isinstance(m, list) or len(m) != n
                    or not all(isinstance(r, list) and len(r) == n for r in m)):
                raise FlowsheetError(f"{w}.{k}: expected a {n} x {n} matrix")


def _check_unit(uid: str, u: Unit, components: list[str]) -> None:
    w = f"units.{uid}"
    t = UNIT_TYPES.get(u.type)
    if t is None:
        raise FlowsheetError(f"{w}.type: unknown unit type {u.type!r}")
    kinds = {**t["required"], **t["optional"]}
    for k in u.params:
        if k not in kinds:
            raise FlowsheetError(f"{w}.params: unknown parameter {k!r} for {u.type} "
                                 f"(allowed: {sorted(kinds)})")
    missing = set(t["required"]) - set(u.params)
    if missing:
        raise FlowsheetError(f"{w}.params: missing {sorted(missing)}")
    if "one_of" in t and sum(k in u.params for k in t["one_of"]) != 1:
        raise FlowsheetError(f"{w}.params: give exactly one of {t['one_of']}")
    for k, kind in kinds.items():
        if k not in u.params:
            continue
        v = u.params[k]
        if kind == "int" and (isinstance(v, bool) or not isinstance(v, int)):
            raise FlowsheetError(f"{w}.params.{k}: expected an integer")
        if kind == "str" and not isinstance(v, str):
            raise FlowsheetError(f"{w}.params.{k}: expected a string")
        if kind == "number" and not isinstance(v, (int, float, Value)):
            raise FlowsheetError(f"{w}.params.{k}: expected a number")
    for k in ("T_K", "P_Pa"):
        if k in u.params and _mean(u.params[k]) <= 0:
            raise FlowsheetError(f"{w}.params.{k}: must be positive")
    if u.type == "column":
        p = u.params
        if not 3 <= p["stages"] or not 2 <= p["feed_stage"] <= p["stages"] - 1:
            raise FlowsheetError(f"{w}.params: need stages >= 3 and 2 <= feed_stage <= stages-1")
    if u.type == "stripper":
        if u.params["bottoms_component"] not in components:
            raise FlowsheetError(f"{w}.params.bottoms_component: not a flowsheet component")
        if not 0 < _mean(u.params["bottoms_mole_fraction"]) < 1:
            raise FlowsheetError(f"{w}.params.bottoms_mole_fraction: must be between 0 and 1")


def _check_feed(f: Feed, components: list[str], where: str) -> None:
    if set(f.mole_fractions) != set(components):
        raise FlowsheetError(f"{where}.mole_fractions: give every component exactly once: "
                             f"{components}")
    xs = [_mean(v) for v in f.mole_fractions.values()]
    if any(x < 0 for x in xs) or abs(sum(xs) - 1.0) > 1e-8:
        raise FlowsheetError(f"{where}.mole_fractions: must be non-negative and sum to 1 "
                             f"(sum {sum(xs):.12g})")
    if _mean(f.flow_kmol_h) < 0:
        raise FlowsheetError(f"{where}.flow_kmol_h: must be non-negative")
    if _mean(f.P_Pa) <= 0:
        raise FlowsheetError(f"{where}.P_Pa: must be positive")
    if (f.T_K is None) == (f.vapor_fraction is None):
        raise FlowsheetError(f"{where}: give exactly one of T_K and vapor_fraction")
    if f.T_K is not None and _mean(f.T_K) <= 0:
        raise FlowsheetError(f"{where}.T_K: must be positive")
    if f.vapor_fraction is not None and not 0 <= _mean(f.vapor_fraction) <= 1:
        raise FlowsheetError(f"{where}.vapor_fraction: must be between 0 and 1")


def load(path) -> Flowsheet:
    return Flowsheet.load(path)


def save(fs: Flowsheet, path) -> None:
    fs.save(path)
