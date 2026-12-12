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
comparing: the home directory becomes ``~`` (``/home/<u>``, ``/Users/<u>``,
``/root``, ``/mnt/<d>/Users/<u>``, ``C:\\Users\\<u>`` and this account's own
home), ``\\`` becomes ``/``, repeated and trailing ``/`` are dropped, and a
Windows drive path compares case-insensitively. A listed project then
matches its own directory and everything below it, never a sibling that
merely shares a prefix (``~/repos/app`` does not allow ``~/repos/app2``).
Listed projects must be absolute or start with ``~``.

Where it applies: `ship` (and its ``--dry-run`` preview and
``--backfill-from-index``) checks each record before it is queued, and every
upload re-checks the batches already waiting in the outbox, so a project
removed from the policy after its records were queued sends nothing more.
`sync` applies the same policy. Without a policy the ssh destination ships
everything, as it always has; an http destination ships nothing (default
deny).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from . import redact

_KEYS = {"agents", "projects"}
_OPTIONAL = {"version", "comment"}
_DRIVE = re.compile(r"^[A-Za-z]:/")


class PolicyError(ValueError):
    """The policy file is missing, unreadable or malformed."""


def normalise(path: str | None) -> str:
    """The comparable form of a path (see the module docstring)."""
    if not path:
        return ""
    out = redact.home_tilde(path, os.path.expanduser("~"))
    out = out.replace("\\", "/")
    out = re.sub(r"/{2,}", "/", out)
    if len(out) > 1:
        out = out.rstrip("/")
    if _DRIVE.match(out):
        out = out.casefold()
    return out


@dataclass(frozen=True)
class Policy:
    agents: frozenset[str]
    projects: tuple[str, ...]
    source: str = ""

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
        if not path:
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
        projects.append(normalise(raw))
    return Policy(frozenset(a.strip() for a in data["agents"]), tuple(projects),
                  source=str(p))
