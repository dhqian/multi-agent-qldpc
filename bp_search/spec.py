"""Sigma_BP recipe: schema validation, canonical hashing, tag derivation, structural diff.

A recipe is the human/LLM-readable description of levels L1-L3 of a candidate
code family. L4 is the build_group(t) referenced by Node.family_id; the rest of
the executable part lives in build_components(t, G). Repair uses sandbox
inspection to check that the two agree (normal_flags, shape, number of terms,
etc. are taken from the code-level check).

Mapping of the four mutation axes to spec fields, used for structural diffs
and comparison analysis:

    L1  local_terms
    L2  shape + scaling_rule (valid_t / n_window)
    L3  stabilizers
    L4  family_id (a Node field; spec.group_family is kept for display only)
"""
from __future__ import annotations

import hashlib
import json
import re

CONSTRUCTION = "coset_orbit_balanced_product"
STAB_MODES = ("single_K", "per_row_col")

# top-level spec fields "owned" by each mutation level
LEVEL_AXES = {
    "L1": ("local_terms",),
    "L2": ("shape", "scaling_rule", "valid_t"),
    "L3": ("stabilizers",),
    "L4": (),
}

# Single source of the overall-weight cap: max_overall_weight in config.toml.
# overall = max(max check row weight, total column weight of a qubit across
# Hx/Hz). main_loop injects it from the eval config at start-up via
# set_overall_weight_cap(); this value is the fallback when nothing is injected
# (cheap/mock runs).
_OVERALL_WEIGHT_CAP = 15

# Single source of require_beyond_LP: require_beyond_lp in the search config,
# injected by main_loop at start-up via set_require_beyond_lp(). It is not a
# per-spec field, so that seeds and agents cannot bypass the guard. Exploration
# policy belongs to the global configuration, not to the agents being scheduled, so
# get_constraints always overrides per-spec values. The default False allows
# everything, including abelian groups (which may also give good codes beyond
# BB); diversity is maintained by the K-structure axis of MAP-Elites, and the
# degenerate_LP/beyond_LP tags are still attached for reporting and analysis.
_REQUIRE_BEYOND_LP = False

# There is no max_local_terms_per_block / max_stabilizer_size cap. Such caps
# were self-reported by candidates and accepted by Repair as given, so
# candidates could simply raise them; they are also redundant as a safeguard:
# every local term contributes at least 1 to the weight, and the harmful
# effects of a large |K| (weight blow-up / smaller D) are already bounded by
# the global overall-weight cap, n_window and group_order_cap. The
# spec.constraints field remains as an optional advisory record for protocol
# compatibility; Repair and the Evaluator ignore its contents.
DEFAULT_CONSTRAINTS = {
    "max_overall_weight": _OVERALL_WEIGHT_CAP,  # the only search measure: max(row weight, total X/Z column weight)
    "require_beyond_LP": _REQUIRE_BEYOND_LP,  # effective value comes from the global override in get_constraints
}


def set_overall_weight_cap(w) -> None:
    """Set the global overall-weight cap (single source: config.toml).

    overall = max(max check row weight, total column weight of a qubit across
    Hx/Hz). 0/None disables the cap (a large sentinel is used). Called by
    main_loop at start-up.
    """
    global _OVERALL_WEIGHT_CAP
    _OVERALL_WEIGHT_CAP = 10 ** 9 if not w else int(w)


def set_require_beyond_lp(flag) -> None:
    """Set the global require_beyond_LP from require_beyond_lp in the search config.

    True rejects, per t, constructions that degenerate to a lifted product
    (LP); False allows everything. Called by main_loop at start-up."""
    global _REQUIRE_BEYOND_LP
    _REQUIRE_BEYOND_LP = bool(flag)


def validate_spec(spec: dict) -> list[str]:
    """Return a list of errors; an empty list means the spec passes.

    Only plain dict-level checks are done here; group-theoretic checks are
    done by Repair through sandbox inspection."""
    errs: list[str] = []
    if not isinstance(spec, dict):
        return ["spec must be a dict"]

    if spec.get("construction") != CONSTRUCTION:
        errs.append(f"construction must be {CONSTRUCTION!r}")
    # The authoritative L4 value is Node.family_id; group_family, if present, is
    # only a human-readable mirror derived from the registry. Legacy monolithic
    # build(t) specs may still carry it.
    if ("group_family" in spec
            and (not isinstance(spec.get("group_family"), str)
                 or not spec.get("group_family"))):
        errs.append("group_family, when present, must be a non-empty string")

    # --- stabilizers ---
    stab = spec.get("stabilizers")
    if not isinstance(stab, dict):
        errs.append("missing stabilizers dict")
        stab = {}
    mode = stab.get("mode")
    if mode not in STAB_MODES:
        errs.append(f"stabilizers.mode must be one of {STAB_MODES}")
    elif mode == "single_K":
        if not stab.get("K"):
            errs.append("single_K mode requires stabilizers.K")
    else:  # per_row_col
        for key in ("K_A_row", "K_A_col", "K_B_row", "K_B_col"):
            if not isinstance(stab.get(key), list) or not stab.get(key):
                errs.append(f"per_row_col mode requires a non-empty list stabilizers.{key}")
    if "normal_flags" in stab and not isinstance(stab["normal_flags"], dict):
        errs.append("stabilizers.normal_flags must be a dict")

    # --- shape ---
    shape = spec.get("shape")
    dims: dict[str, tuple[int, int]] = {}
    if not isinstance(shape, dict):
        errs.append("missing shape dict")
    else:
        for key in ("A", "B"):
            v = shape.get(key)
            if (not isinstance(v, (list, tuple)) or len(v) != 2
                    or not all(isinstance(x, int) and x >= 1 for x in v)):
                errs.append(f"shape.{key} must be two positive integers [m, n]")
            else:
                dims[key] = (v[0], v[1])

    # in per_row_col mode the subgroup-list lengths must match the shape
    if mode == "per_row_col" and dims:
        expect = {"K_A_row": dims.get("A", (0, 0))[0],
                  "K_A_col": dims.get("A", (0, 0))[1],
                  "K_B_row": dims.get("B", (0, 0))[0],
                  "K_B_col": dims.get("B", (0, 0))[1]}
        for key, n in expect.items():
            v = stab.get(key)
            if isinstance(v, list) and n and len(v) != n:
                errs.append(f"stabilizers.{key} length {len(v)} disagrees with the shape requirement {n}")

    # --- local_terms ---
    lt = spec.get("local_terms")
    if not isinstance(lt, dict):
        errs.append("missing local_terms dict")
    else:
        for key in ("A", "B"):
            block = lt.get(key)
            if not isinstance(block, list) or not block:
                errs.append(f"local_terms.{key} must be an m x n nested list")
                continue
            if key in dims:
                m, n = dims[key]
                if len(block) != m or any(not isinstance(row, list) or len(row) != n
                                          for row in block):
                    errs.append(f"local_terms.{key} shape disagrees with shape.{key}")
            for row in block if isinstance(block, list) else []:
                for entry in row if isinstance(row, list) else []:
                    if not isinstance(entry, list):
                        errs.append(f"local_terms.{key} entries must be lists (F_2 sums)")
                        break

    # --- scaling_rule / constraints ---
    sr = spec.get("scaling_rule")
    if not isinstance(sr, dict):
        errs.append("missing scaling_rule dict")
    else:
        nw = sr.get("n_window")
        if (not isinstance(nw, (list, tuple)) or len(nw) != 2
                or not all(isinstance(x, int) for x in nw) or nw[0] > nw[1]):
            errs.append("scaling_rule.n_window must be [n_min, n_max]")

    # constraints is an optional advisory field: if present it must be a dict,
    # but its contents are neither validated nor used (all hard caps have a
    # single global source; see get_constraints).
    cons = spec.get("constraints")
    if cons is not None and not isinstance(cons, dict):
        errs.append("constraints must be a dict when present (advisory only; "
                    "all hard caps are global)")

    return errs


def get_constraints(spec: dict) -> dict:
    """Return the effective constraints, which come from a single global source.

    Per-spec constraints are always ignored (advisory record only):
      * overall-weight cap: max_overall_weight in config.toml, measured as
        max(max row weight, total column weight of a qubit across Hx/Hz);
      * require_beyond_LP: require_beyond_lp in the search config
        (exploration policy is global and not delegated to the agent that
        writes the spec).
    Candidate-supplied caps (e.g. max_local_terms / max_stabilizer_size) are
    never merged in, so candidates cannot loosen their own checks."""
    return {
        "max_overall_weight": _OVERALL_WEIGHT_CAP,  # the only search weight cap
        "require_beyond_LP": _REQUIRE_BEYOND_LP,  # single source: the search config
    }


def canonical_spec_hash(spec: dict) -> str:
    """First 16 hex digits of the sha256 of the canonical JSON; used for spec-level dedup."""
    blob = json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def canonical_candidate_hash(spec: dict, family_id: str = "") -> str:
    """Node-level dedup key: identical L1-L3 recipes are duplicates only within the same H(t) family."""
    blob = json.dumps(
        {"family_id": str(family_id or ""), "spec": spec},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Tag derivation: GraphManager derives the authoritative structure tags from   #
# the final spec / champion inspection                                         #
# --------------------------------------------------------------------------- #
_FAMILY_CANON = [
    (
        re.compile(
            r"(?:^|[^A-Za-z0-9])S_?(?:\{?[Nn]\}?|\{?\d+\}?)(?:$|[^A-Za-z0-9])|symmetric",
            re.I,
        ),
        "S_n",
    ),
    (re.compile(r"D_?\{?m\}?|dihedral", re.I), "dihedral"),
    (re.compile(r"Dic|dicyclic|quaternion", re.I), "dicyclic"),
    (re.compile(r"PSL", re.I), "psl"),
    (re.compile(r"PGL", re.I), "pgl"),
    (re.compile(r"(?:^|[^A-Za-z])SL\s*\(", re.I), "sl"),
    (
        re.compile(
            r"(?:^|[^A-Za-z0-9])A_?(?:\{?[Nn]\}?|\{?\d+\}?)(?:$|[^A-Za-z0-9])|alternating",
            re.I,
        ),
        "alternating",
    ),
    (re.compile(r"semidirect|rtimes|\\rtimes|⋊", re.I), "semidirect"),
    # three fixed-width negative lookbehinds keep "non-abelian" from matching abelian
    (re.compile(r"Z_?\{?\d+\}?\s*[x×]\s*Z|"
                r"(?<!non-)(?<!non_)(?<!non )\babelian\b|bivariate", re.I),
     "abelian"),
    (re.compile(r"Z_?\{?[a-z0-9]+\}?|cyclic", re.I), "cyclic"),
]

# Preferred format: "<stable_family_name>: <description>". The family name is
# only a stable MAP-Elites classification key; the natural-language text after
# the colon stays in the spec for humans/LLMs. Seeds/specs without the prefix
# fall back to the matchers above.
_STABLE_FAMILY_PREFIX = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9_-]{0,31})\s*:\s*\S")
_STABLE_FAMILY_ALIASES = {
    "symmetric": "S_n", "s_n": "S_n", "sn": "S_n",
}

_K_STRUCTURE_TAGS = frozenset({
    "K:trivial", "normal_K", "non_normal_K", "mixed_normal_K",
})
_LP_STRUCTURE_TAGS = frozenset({"degenerate_LP", "beyond_LP"})
_STRUCTURE_TAG_PREFIXES = ("family:", "stab:", "shape:")


def canon_family_tag(group_family: str) -> str:
    text = group_family or ""
    prefixed = _STABLE_FAMILY_PREFIX.match(text)
    if prefixed:
        raw = prefixed.group(1)
        tag = _STABLE_FAMILY_ALIASES.get(raw.lower(), raw.lower())
        return f"family:{tag}"
    for pat, tag in _FAMILY_CANON:
        if pat.search(text):
            return f"family:{tag}"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", (text or "unknown")).strip("_")[:24]
    return f"family:{slug or 'unknown'}"


def is_authoritative_structure_tag(tag: str) -> bool:
    """Whether the tag must be decided by the final spec/champion inspection rather than trusted from the Idea."""
    return (tag in _K_STRUCTURE_TAGS or tag in _LP_STRUCTURE_TAGS
            or any(tag.startswith(prefix) for prefix in _STRUCTURE_TAG_PREFIXES))


def keep_semantic_tags(tags: list[str] | tuple[str, ...] | None) -> list[str]:
    """Keep the Idea's semantic research tags; drop authoritative structure facts (family/K/LP/shape/stab)."""
    return [tag for tag in (tags or [])
            if isinstance(tag, str) and not is_authoritative_structure_tag(tag)]


def merge_derived_tags(existing: list[str], derived: list[str]) -> list[str]:
    """Replace authoritative structure tags by the deterministic derived ones; keep semantic tags such as folding/literature."""
    return sorted(set(keep_semantic_tags(existing)) | set(derived))


def derive_tags(spec: dict, inspect_info: dict | None = None,
                family_id: str = "") -> list[str]:
    """Derive concept tags from the recipe (plus an optional sandbox inspect result).

    The normality computed by inspection takes precedence over the normal_flags
    declared in the spec (the code-level check is authoritative)."""
    tags = ([f"family:{family_id}"] if family_id
            else [canon_family_tag(spec.get("group_family", ""))])
    stab = spec.get("stabilizers") or {}
    mode = stab.get("mode", "single_K")
    tags.append(f"stab:{mode}")

    normal_flags: dict = {}
    if inspect_info and isinstance(inspect_info.get("normal_flags"), dict):
        normal_flags = inspect_info["normal_flags"]
    elif isinstance(stab.get("normal_flags"), dict):
        normal_flags = stab["normal_flags"]

    trivial = bool(inspect_info.get("all_K_trivial")) if inspect_info else False
    if trivial:
        tags.append("K:trivial")            # pure LP
    elif normal_flags:
        vals = [bool(v) for v in normal_flags.values()]
        if all(vals):
            tags.append("normal_K")
        elif not any(vals):
            tags.append("non_normal_K")
        else:
            tags.append("mixed_normal_K")

    if inspect_info is not None:
        tags.append("beyond_LP" if not inspect_info.get("degenerate_LP", True)
                    else "degenerate_LP")

    shape = spec.get("shape") or {}
    a, b = shape.get("A"), shape.get("B")
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        tags.append(f"shape:A{a[0]}x{a[1]}_B{b[0]}x{b[1]}")
    return tags


# family/stab/shape tags are authoritative (derived from the stable
# "<stable_family_name>: ..." prefix of group_family and the per-t
# inspect_summary) and are decided by merge_derived_tags /
# is_authoritative_structure_tag above. Structure tags self-reported by an Idea
# are dropped by keep_semantic_tags when the Node is created, so a niche can
# never carry contradictory tags such as normal_K + non_normal_K.


# --------------------------------------------------------------------------- #
# Structural diff: the "structural difference" used in comparison analysis     #
# --------------------------------------------------------------------------- #
def _axis_blob(spec: dict, fields: tuple[str, ...]) -> str:
    return json.dumps({f: spec.get(f) for f in fields}, sort_keys=True, default=str)


def changed_axes(spec_a: dict, spec_b: dict, family_id_a: str | None = None,
                 family_id_b: str | None = None) -> list[str]:
    """Return the axes on which two final recipes differ.

    L4 is compared by ``family_id`` only. Only when no family id is given does
    it fall back to ``spec.group_family`` of legacy records, so that a display
    name never becomes an identity again.
    """
    out = []
    for level, fields in LEVEL_AXES.items():
        if level == "L4":
            continue
        if _axis_blob(spec_a, fields) != _axis_blob(spec_b, fields):
            out.append(level)
    if family_id_a is not None or family_id_b is not None:
        if str(family_id_a or "") != str(family_id_b or ""):
            out.append("L4")
    elif _axis_blob(spec_a, ("group_family",)) != _axis_blob(
            spec_b, ("group_family",)):
        out.append("L4")
    return out


def structural_distance(spec_a: dict, spec_b: dict,
                        family_id_a: str | None = None,
                        family_id_b: str | None = None) -> int:
    """Structural difference = number of changed axes (>= 0; for comparison analysis, single-axis edges score highest)."""
    return len(changed_axes(
        spec_a, spec_b, family_id_a=family_id_a, family_id_b=family_id_b))


def spec_summary(spec: dict, max_len: int = 200) -> str:
    """One-line recipe summary used in digests and prompts."""
    stab = spec.get("stabilizers") or {}
    shape = spec.get("shape") or {}
    parts = [
        spec.get("group_family", "?"),
        f"mode={stab.get('mode', '?')}",
        f"K={stab.get('K', '(per_row_col)')}" if stab.get("mode") == "single_K" else "",
        f"shape=A{shape.get('A')}xB{shape.get('B')}",
    ]
    s = " | ".join(p for p in parts if p)
    return s[:max_len]
