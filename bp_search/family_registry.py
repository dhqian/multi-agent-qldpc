"""Parameterized host-group families.

A ``GroupFamily`` is exactly one executable construction ``H(t)``.  Candidate
nodes reference it by ``family_id`` and provide only the remaining code-family
recipe (stabilizers, prototype shape, and local terms).

The registry deliberately does *not* try to decide abstract group isomorphism.
Identity is operational: the same registered builder means the same family.
Exact builder duplicates are collapsed by an AST-normalized source digest;
anything more semantic requires an explicit human/curator decision.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field


_FAMILY_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_STATUS_ORDER = {"validated_unseeded": 0, "active": 1, "rejected": -1}


class FamilyRegistryError(ValueError):
    """A family draft or registry operation is invalid."""


def normalized_source_digest(src: str) -> str:
    """Hash executable syntax, ignoring comments and formatting."""
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        raise FamilyRegistryError(f"family source syntax error: {exc}") from exc
    blob = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class GroupFamily:
    """One registered parameterized host construction ``H(t)``."""

    family_id: str
    canonical_name: str
    host_definition: str
    parameter_domain: str
    build_group_src: str
    builder_digest: str
    probe_ts: list[int] = field(default_factory=list)
    status: str = "validated_unseeded"
    created_by_call_id: str | None = None
    source_idea_id: str | None = None
    created_at: float = field(default_factory=time.time)
    validation: dict = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return f"{self.canonical_name}: {self.host_definition}"

    def to_dict(self) -> dict:
        return {
            "family_id": self.family_id,
            "canonical_name": self.canonical_name,
            "host_definition": self.host_definition,
            "parameter_domain": self.parameter_domain,
            "build_group_src": self.build_group_src,
            "builder_digest": self.builder_digest,
            "probe_ts": self.probe_ts,
            "status": self.status,
            "created_by_call_id": self.created_by_call_id,
            "source_idea_id": self.source_idea_id,
            "created_at": self.created_at,
            "validation": self.validation,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GroupFamily":
        src = str(data.get("build_group_src") or "")
        digest = str(data.get("builder_digest") or "")
        if src and not digest:
            digest = normalized_source_digest(src)
        family_id = str(data.get("family_id") or "")
        if not family_id and digest:
            family_id = f"family-{digest[:16]}"
        return cls(
            family_id=family_id,
            canonical_name=str(data.get("canonical_name") or ""),
            host_definition=str(data.get("host_definition") or ""),
            parameter_domain=str(data.get("parameter_domain") or ""),
            build_group_src=src,
            builder_digest=digest,
            probe_ts=[int(t) for t in (data.get("probe_ts") or [])],
            status=str(data.get("status") or "validated_unseeded"),
            created_by_call_id=data.get("created_by_call_id"),
            source_idea_id=data.get("source_idea_id"),
            created_at=float(data.get("created_at") or time.time()),
            validation=dict(data.get("validation") or {}),
        )


def family_from_draft(draft: dict, *, call_id: str | None = None,
                      idea_id: str | None = None) -> GroupFamily:
    """Normalize a Worker/seed family draft into an immutable family record."""
    if not isinstance(draft, dict):
        raise FamilyRegistryError("family draft must be an object")
    name = str(draft.get("canonical_name") or "").strip()
    if not _FAMILY_NAME_RE.fullmatch(name):
        raise FamilyRegistryError(
            "canonical_name must start with a letter, contain only "
            "letters/digits/_/-, and be at most 64 characters")
    definition = str(draft.get("host_definition") or "").strip()
    if not definition:
        raise FamilyRegistryError("host_definition must be non-empty")
    domain = str(draft.get("parameter_domain") or "").strip()
    if not domain:
        raise FamilyRegistryError("parameter_domain must be non-empty")
    src = str(draft.get("build_group_src") or "").strip()
    if not src:
        raise FamilyRegistryError(
            "build_group_src must be a non-empty module defining build_group(t)")
    digest = normalized_source_digest(src)
    raw_probe_ts = draft.get("probe_ts") or []
    try:
        probe_ts = sorted({int(t) for t in raw_probe_ts if int(t) > 0})
    except (TypeError, ValueError) as exc:
        raise FamilyRegistryError("probe_ts must contain positive integers") from exc
    if not probe_ts:
        raise FamilyRegistryError(
            "probe_ts must contain at least one legal sample parameter")
    return GroupFamily(
        family_id=f"family-{digest[:16]}",
        canonical_name=name,
        host_definition=definition,
        parameter_domain=domain,
        build_group_src=src + "\n",
        builder_digest=digest,
        probe_ts=probe_ts,
        created_by_call_id=call_id,
        source_idea_id=idea_id,
    )


class FamilyRegistry:
    """Run-local, append-only registry with last-write-wins recovery."""

    def __init__(self, run_dir: str | None = None):
        self.run_dir = run_dir
        self.path = os.path.join(run_dir, "families.jsonl") if run_dir else None
        self.families: dict[str, GroupFamily] = {}
        self._by_digest: dict[str, str] = {}
        self._by_name: dict[str, str] = {}
        if self.path and os.path.exists(self.path):
            self.load()

    def __len__(self) -> int:
        return len(self.families)

    def get(self, family_id: str) -> GroupFamily | None:
        return self.families.get(str(family_id or ""))

    def require(self, family_id: str) -> GroupFamily:
        family = self.get(family_id)
        if family is None:
            raise FamilyRegistryError(f"unknown family_id {family_id!r}")
        return family

    def find_by_name(self, name: str) -> GroupFamily | None:
        family_id = self._by_name.get(str(name or "").lower())
        return self.families.get(family_id) if family_id else None

    def register(self, family: GroupFamily) -> tuple[GroupFamily, bool]:
        """Register once; exact builder duplicates reuse the existing record."""
        duplicate_id = self._by_digest.get(family.builder_digest)
        if duplicate_id:
            existing = self.families[duplicate_id]
            if (_STATUS_ORDER.get(family.status, 0)
                    > _STATUS_ORDER.get(existing.status, 0)):
                existing.status = family.status
                if family.validation:
                    existing.validation = dict(family.validation)
                self._persist(existing)
            return existing, False

        name_key = family.canonical_name.lower()
        name_owner = self._by_name.get(name_key)
        if name_owner and name_owner != family.family_id:
            raise FamilyRegistryError(
                f"family_name_conflict: {family.canonical_name!r} already belongs "
                f"to {name_owner}")
        self.families[family.family_id] = family
        self._by_digest[family.builder_digest] = family.family_id
        self._by_name[name_key] = family.family_id
        self._persist(family)
        return family, True

    def mark_active(self, family_id: str) -> GroupFamily:
        family = self.require(family_id)
        if family.status != "active":
            family.status = "active"
            self._persist(family)
        return family

    def summaries(self, node_counts: dict[str, int] | None = None) -> list[dict]:
        counts = node_counts or {}
        return [
            {
                "family_id": f.family_id,
                "canonical_name": f.canonical_name,
                "host_definition": f.host_definition,
                "parameter_domain": f.parameter_domain,
                "status": f.status,
                "node_count": int(counts.get(f.family_id, 0)),
            }
            for f in sorted(
                self.families.values(),
                key=lambda item: (-int(counts.get(item.family_id, 0)),
                                  item.canonical_name.lower()))
        ]

    def load(self) -> None:
        self.families.clear()
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    raw = json.loads(line)
                    family = GroupFamily.from_dict(raw)
                except (ValueError, TypeError):
                    continue
                if family.family_id:
                    self.families[family.family_id] = family
        self._reindex()

    def _reindex(self) -> None:
        self._by_digest = {
            family.builder_digest: family.family_id
            for family in self.families.values() if family.builder_digest
        }
        self._by_name = {
            family.canonical_name.lower(): family.family_id
            for family in self.families.values() if family.canonical_name
        }

    def _persist(self, family: GroupFamily) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(
                family.to_dict(), ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
