"""Ship policy: which agents and projects may leave this machine.

A policy is a small JSON file::

    {"agents": ["claude-code", "codex"],
     "projects": ["~/repos/sessionhull", "/srv/work/site"]}

Both keys are required, and nothing else is accepted, so a typo can never
widen what ships. A record ships only when its agent is listed **and** its
project is listed. ``"*"`` in either list allows every value.

**Project** means the record's working directory (``cwd``); a record without
one (memory files, docs) is judged by its ``origin`` path instead. Both the
record's path and each listed project are normalised the same way before
comparing: ``\\`` becomes ``/``, repeated and trailing ``/`` and ``.``
segments are dropped, a Windows drive path compares case-insensitively, and
**this account's own home** (``~``; on Windows also ``%USERPROFILE%``)
becomes ``~``. Another user's home is *not* ``~``: on a shared machine
``~/repos/app`` never allows ``/home/<someone-else>/repos/app`` (list that
path in full to allow it). A path with a ``..`` segment is never allowed,
and a listed project may not contain one. A listed project then matches its
own directory and everything below it, segment by segment, never a sibling
that merely shares a prefix (``~/repos/app`` does not allow
``~/repos/app2``). Listed projects must be absolute or start with ``~``.

Where it applies: `ship` (and its ``--dry-run`` preview and
``--backfill-from-index``) checks each record before it is queued, and every
upload re-checks the batches already waiting in the outbox, so a project
removed from the policy after its records were queued sends nothing more.
Each destination has its own policy (see ``ship.policy_for``): an http
destination ships nothing without one (default deny); the ssh destination
ignores every policy unless one is named for it, so a policy meant for a
new hub never narrows the existing one.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import config

_KEYS = {"agents", "projects"}
_OPTIONAL = {"version", "comment"}
_DRIVE = re.compile(r"^[A-Za-z]:/")


class PolicyError(ValueError):
    """The policy file is missing, unreadable or malformed."""


def _clean(path: str) -> str:
    """Unicode NFC, separators as ``/``, no repeated or trailing ``/``, no
    ``.`` segments, a drive path case-folded. A Windows network path keeps
    its leading ``//`` (so ``\\\\server\\share`` never equals ``/server/share``).
    ``..`` is kept (and then refused)."""
    out = unicodedata.normalize("NFC", path).replace("\\", "/")
    unc = out.startswith("//") and not out.startswith("///")
    out = re.sub(r"/{2,}", "/", out)
    if unc:
        out = "/" + out
    parts = out.split("/")
    if "." in parts:
        out = "/".join(p for p in parts if p != ".") or "/"
    if len(out) > 1:
        out = out.rstrip("/")
    if _DRIVE.match(out) or re.match(r"^[A-Za-z]:$", out):
        out = out.casefold()
    return out


def own_homes() -> tuple[str, ...]:
    """This account's home directory, cleaned: ``~`` and, on Windows,
    ``%USERPROFILE%``. Never anyone else's. Elsewhere ``USERPROFILE`` is
    ignored: a stray one (WSL interop, a copied environment) is not this
    account's home and must not make ``~`` entries compare case-blind."""
    out: list[str] = []
    profile = (os.environ.get("USERPROFILE") or "") if config.WINDOWS else ""
    for raw in (os.path.expanduser("~"), profile):
        if raw and raw != "~":
            home = _clean(raw)
            if len(home) > 1 and home not in out:
                out.append(home)
    return tuple(out)


def normalise(path: str | None, homes: tuple[str, ...] | None = None) -> str:
    """The comparable form of a path (see the module docstring)."""
    if not path:
        return ""
    out = _clean(path)
    homes = own_homes() if homes is None else homes
    for home in homes:
        if out == home or out.startswith(home + "/"):
            return "~" + out[len(home):]
    if out.startswith("~") and any(_DRIVE.match(h) for h in homes):
        # A home on a Windows drive is case-folded with its drive path, so
        # a ``~`` policy entry for it must be too. Keyed to the home's form,
        # not the platform: a path under a home that was not folded (a
        # network-share profile) is not folded either, and the two forms
        # must agree to match. own_homes() yields a drive home only on
        # Windows.
        return out.casefold()
    return out


def escapes(path: str) -> bool:
    """Whether a normalised path has a ``..`` segment."""
    return ".." in path.split("/")


@dataclass(frozen=True)
class Policy:
    agents: frozenset[str]
    projects: tuple[str, ...]
    source: str = ""

    def digest(self) -> str:
        """Identity of what this policy allows: changes when it does."""
        return hashlib.sha256(json.dumps(
            [sorted(self.agents), sorted(self.projects)]).encode()).hexdigest()

    def project_of(self, cwd: str | None, origin: str | None) -> str:
        return normalise(cwd) or normalise(origin)

    def denies(self, agent: str | None, cwd: str | None,
               origin: str | None) -> str | None:
        """None when the record may ship, else why not (``agent`` or
        ``project``)."""
        if "*" not in self.agents and (agent or "") not in self.agents:
            return "agent"
        if "*" in self.projects:
            return None
        path = self.project_of(cwd, origin)
        if not path or escapes(path):
            return "project"
        for project in self.projects:
            if path == project or path.startswith(project.rstrip("/") + "/"):
                return None
        return "project"


def load(path: str | os.PathLike) -> Policy:
    """Read and validate a policy file. Raises PolicyError."""
    p = Path(path).expanduser()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PolicyError(f"cannot read ship policy {p}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise PolicyError(f"ship policy {p} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PolicyError(f"ship policy {p} must be a JSON object")
    unknown = set(data) - _KEYS - _OPTIONAL
    if unknown:
        raise PolicyError(f"ship policy {p}: unknown key(s) {sorted(unknown)} "
                          "(allowed: agents, projects)")
    missing = _KEYS - set(data)
    if missing:
        raise PolicyError(f"ship policy {p}: missing {sorted(missing)}; both "
                          "'agents' and 'projects' must be listed")
    if data.get("version", 1) != 1:
        raise PolicyError(f"ship policy {p}: unsupported version {data['version']!r}")
    for key in sorted(_KEYS):
        value = data[key]
        if not isinstance(value, list) or not all(
                isinstance(v, str) and v.strip() for v in value):
            raise PolicyError(f"ship policy {p}: '{key}' must be a list of "
                              "non-empty strings")
    projects = []
    for raw in data["projects"]:
        raw = raw.strip()
        if raw == "*":
            projects.append("*")
            continue
        if not (raw.startswith(("/", "~", "\\")) or re.match(r"^[A-Za-z]:[\\/]", raw)):
            raise PolicyError(f"ship policy {p}: project {raw!r} must be an "
                              "absolute path or start with ~")
        clean = normalise(raw)
        if escapes(clean):
            raise PolicyError(f"ship policy {p}: project {raw!r} must not contain '..'")
        projects.append(clean)
    return Policy(frozenset(a.strip() for a in data["agents"]), tuple(projects),
                  source=str(p))
