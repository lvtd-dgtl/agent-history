"""Bearer tokens for `agent-history mcp`: scopes, tenants, rate limits.

A token is a random string the MCP client (the router) sends as
``Authorization: Bearer <token>``. The hub stores only its SHA-256, in a JSON
file that must be ``0600`` and owned by the user running the server:

    {"tokens": [
      {"name": "router-read",  "sha256": "<hex>", "scope": ["read"],  "tenant": "kim"},
      {"name": "router-write", "sha256": "<hex>", "scope": ["write"], "tenant": "kim",
       "machine": "claude-ai"}
    ]}

- ``scope``: ``read`` (``history_recall``, ``history_show``, ``history_fact_get``)
  and/or ``write`` (``history_record``, ``history_note``, ``history_fact``). A
  write token cannot read and a read token cannot write. ``ingest`` is a
  separate privilege for batch upload: it opens no MCP tool at all, and the
  HTTP front door refuses a token that has only ``ingest`` (403).
- ``tenant``: the one tenant index this token opens (``null`` on a hub without
  tenants). Never taken from the request.
- ``machine``: the provenance a write token's records are filed under (the
  inbox directory), so the index says which client wrote them. Default
  ``mcp-<name>``.

Tokens can also come from the environment for a single-tenant setup
(``AGENT_HISTORY_MCP_READ_TOKEN`` / ``AGENT_HISTORY_MCP_WRITE_TOKEN``, tenant
``AGENT_HISTORY_MCP_TENANT``). Never from argv: a command line is visible to
every local user in ``ps``.

Nothing in this module prints or logs a token.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import config

SCOPES = ("read", "write", "ingest")
# The scopes that open anything over MCP. ``ingest`` is deliberately not one.
MCP_SCOPES = frozenset({"read", "write"})
TOKEN_PREFIX = "ahmcp_"
MIN_TOKEN_CHARS = 32
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
_MACHINE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

# Calls per minute per token. Cheap protection against a runaway agent loop,
# not a security boundary: the router in front has its own limits.
RATE_PER_MINUTE = {"read": 60, "write": 20}


class TokenConfigError(RuntimeError):
    """The token file is missing, unreadable, too permissive, or malformed."""


@dataclass(frozen=True)
class Identity:
    name: str
    scopes: frozenset[str]
    tenant: str | None
    machine: str

    def can(self, scope: str) -> bool:
        return scope in self.scopes

    @property
    def uses_mcp(self) -> bool:
        """True when some MCP tool is open to this identity."""
        return bool(self.scopes & MCP_SCOPES)


def tokens_path() -> Path:
    raw = (config._env("AGENT_HISTORY_MCP_TOKENS", "") or "").strip()
    return Path(raw).expanduser() if raw else config.data_home() / "mcp-tokens.json"


def digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def _check_file_mode(path: Path, st: os.stat_result | None = None) -> None:
    """Refuse a token file anyone but its owner could read or replace."""
    if config.WINDOWS:
        return
    st = st or path.stat()
    if st.st_mode & 0o077:
        raise TokenConfigError(
            f"{path} must be mode 0600 (it is {oct(st.st_mode & 0o777)}); "
            f"run: chmod 600 {path}")
    if hasattr(os, "geteuid") and st.st_uid != os.geteuid():
        raise TokenConfigError(f"{path} is not owned by the user running the server")


Stamp = tuple


def _stamp_of(st: os.stat_result, raw: bytes) -> Stamp:
    """Which file, and which version of it. Device and inode catch an atomic
    replace that keeps size and mtime; mode, owner and ctime catch a chmod or
    chown, which leaves mtime alone. The content hash catches an in-place
    rewrite that keeps size and mtime, which metadata alone cannot on
    Windows (there ``st_ctime`` is the creation time and the file keeps its
    index) nor on a filesystem with a coarse ctime. The file is a few
    hundred bytes, so reading it on each check is cheap."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
            st.st_mode, st.st_uid, hashlib.sha256(raw).digest())


def _parse_entry(raw: object, where: str) -> tuple[bytes, Identity]:
    if not isinstance(raw, dict):
        raise TokenConfigError(f"{where}: each token must be an object")
    name = raw.get("name")
    if not isinstance(name, str) or not _NAME.match(name):
        raise TokenConfigError(f"{where}: invalid name {name!r}")
    hexd = raw.get("sha256")
    if not isinstance(hexd, str) or not _HEX64.match(hexd):
        raise TokenConfigError(f"{where} ({name}): sha256 must be 64 lowercase hex chars")
    scope = raw.get("scope")
    scopes = [scope] if isinstance(scope, str) else scope
    if (not isinstance(scopes, list) or not scopes
            or any(s not in SCOPES for s in scopes)):
        raise TokenConfigError(
            f"{where} ({name}): scope must be read, write, ingest, or a list of them")
    tenant = raw.get("tenant")
    if tenant is not None and (not isinstance(tenant, str) or not config.valid_tenant(tenant)):
        raise TokenConfigError(f"{where} ({name}): invalid tenant {tenant!r}")
    machine = raw.get("machine") or f"mcp-{name}"
    if not isinstance(machine, str) or not _MACHINE.match(machine):
        raise TokenConfigError(f"{where} ({name}): invalid machine {machine!r}")
    return bytes.fromhex(hexd), Identity(name, frozenset(scopes), tenant, machine)


class TokenStore:
    """Token digests and the identity each maps to.

    The file is re-read when it changes (a different file, size, times, mode
    or owner), so adding or revoking a token takes effect without a restart.

    When the file turns invalid (unreadable, too permissive, wrong owner,
    malformed):

    - on a hub (``AGENT_HISTORY_HUB``, or ``fail_closed=True``) every cached
      token stops working at once, environment tokens included, until a valid
      file is back: a file someone else can write is not trusted to have
      revoked nothing.
    - elsewhere the last good set stays in force, so a typo in a hand edit
      does not lock a single-user setup out.

    Either way nobody is let in on a file that failed to load.
    """

    _FAILED: Stamp = (-1,)

    def __init__(self, path: Path | None = None, *, use_env: bool = True,
                 fail_closed: bool | None = None) -> None:
        self.path = path or tokens_path()
        self.use_env = use_env
        self.fail_closed = config.hub_mode() if fail_closed is None else fail_closed
        self._entries: list[tuple[bytes, Identity]] = []
        self._stamp: Stamp | None = None
        self._lock = threading.Lock()
        self.reload(strict=True)

    # -- loading -------------------------------------------------------------

    def _env_entries(self) -> list[tuple[bytes, Identity]]:
        if not self.use_env:
            return []
        tenant = (config._env("AGENT_HISTORY_MCP_TENANT", "") or "").strip() or None
        if tenant is not None and not config.valid_tenant(tenant):
            raise TokenConfigError(f"AGENT_HISTORY_MCP_TENANT: invalid tenant {tenant!r}")
        machine = (config._env("AGENT_HISTORY_MCP_MACHINE", "") or "").strip() or "mcp-env"
        if not _MACHINE.match(machine):
            raise TokenConfigError(f"AGENT_HISTORY_MCP_MACHINE: invalid machine {machine!r}")
        out = []
        for scope in ("read", "write"):
            var = f"AGENT_HISTORY_MCP_{scope.upper()}_TOKEN"
            token = (os.environ.get(var) or "").strip()
            if not token:
                continue
            if len(token) < MIN_TOKEN_CHARS:
                raise TokenConfigError(f"{var} is shorter than {MIN_TOKEN_CHARS} characters")
            out.append((digest(token),
                        Identity(f"env-{scope}", frozenset([scope]), tenant, machine)))
        return out

    def _file_entries(self) -> tuple[list[tuple[bytes, Identity]], Stamp | None]:
        """The file's tokens and the stamp of exactly the bytes read: mode,
        owner and identity come from the open descriptor, not a second
        lookup of the path."""
        try:
            fh = open(self.path, "rb")
        except FileNotFoundError:
            return [], None
        except OSError as exc:
            raise TokenConfigError(f"cannot read {self.path}: {exc}") from None
        with fh:
            try:
                st = os.fstat(fh.fileno())
                _check_file_mode(self.path, st)
                raw = fh.read()
            except OSError as exc:
                raise TokenConfigError(f"cannot read {self.path}: {exc}") from None
        try:
            data = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise TokenConfigError(f"cannot read {self.path}: {exc}") from None
        tokens = data.get("tokens") if isinstance(data, dict) else None
        if not isinstance(tokens, list):
            raise TokenConfigError(f'{self.path}: expected {{"tokens": [...]}}')
        entries = [_parse_entry(t, str(self.path)) for t in tokens]
        names = [i.name for _, i in entries]
        if len(set(names)) != len(names):
            raise TokenConfigError(f"{self.path}: duplicate token name")
        return entries, _stamp_of(st, raw)

    def _file_stamp(self) -> Stamp | None:
        try:
            with open(self.path, "rb") as fh:
                return _stamp_of(os.fstat(fh.fileno()), fh.read())
        except FileNotFoundError:
            return None
        except OSError:
            return self._FAILED  # never equal to a good stamp: try again

    def reload(self, strict: bool = False) -> None:
        # Read and swap under one lock, so two concurrent reloads cannot
        # finish out of order and put back an older set with its older stamp.
        with self._lock:
            try:
                file_entries, stamp = self._file_entries()
                entries = file_entries + self._env_entries()
            except TokenConfigError:
                if strict:
                    raise
                if self.fail_closed:
                    self._entries = []
                    self._stamp = self._FAILED  # re-checked on every call
                return  # elsewhere: keep the last good set
            self._entries = entries
            self._stamp = stamp

    def __len__(self) -> int:
        return len(self._entries)

    # -- checking ------------------------------------------------------------

    def authenticate(self, token: str | None) -> Identity | None:
        """The identity for ``token``, or None. Every stored digest is
        compared, in constant time, whatever matches first."""
        if self._stamp == self._FAILED or self._file_stamp() != self._stamp:
            self.reload()
        if not token:
            return None
        candidate = digest(token)
        found: Identity | None = None
        for stored, identity in self._entries:
            if hmac.compare_digest(stored, candidate) and found is None:
                found = identity
        return found


def bearer(value: str | None) -> str | None:
    """The token from an ``Authorization`` header value."""
    if not value:
        return None
    match = re.match(r"^\s*Bearer\s+(\S+)\s*$", value, re.IGNORECASE)
    return match.group(1) if match else None


class RateLimiter:
    """Sliding one-minute window per (token, scope)."""

    def __init__(self, per_minute: dict[str, int] | None = None,
                 clock=time.monotonic) -> None:
        self.per_minute = dict(per_minute or RATE_PER_MINUTE)
        self.clock = clock
        self._hits: dict[tuple[str, str], collections.deque] = {}
        self._lock = threading.Lock()

    def allow(self, who: str, scope: str) -> bool:
        limit = self.per_minute.get(scope, 0)
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault((who, scope), collections.deque())
            while hits and now - hits[0] >= 60:
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            return True


# -------------------------------------------------------------- file editing

def _write_file(path: Path, tokens: list[dict]) -> None:
    if not path.parent.exists():
        path.parent.mkdir(parents=True)
        if not config.WINDOWS:
            path.parent.chmod(0o700)
    tmp =path.with_name(f".{path.name}.{os.getpid()}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    with os.fdopen(os.open(tmp, flags, 0o600), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"tokens": tokens}, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    config.secure_file(path)


def _read_raw(path: Path) -> list[dict]:
    if not path.exists():
        return []
    _check_file_mode(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("tokens", []))


@contextlib.contextmanager
def _editing(path: Path):
    """Hold the token file's lock across a read-modify-write, so two token
    commands at once cannot both start from the same contents: the second
    write would undo the first, even bring back a rotated-out secret."""
    from .trigger import _exclusive

    if not path.parent.exists():
        path.parent.mkdir(parents=True)
        if not config.WINDOWS:
            path.parent.chmod(0o700)
    with _exclusive(path.with_name(f".{path.name}.lock"), timeout=EDIT_LOCK_TIMEOUT) as held:
        if not held:
            raise TokenConfigError(f"another token command is editing {path}; try again")
        yield


EDIT_LOCK_TIMEOUT = 10  # seconds to wait for another token command


def add_token(name: str, scopes: list[str], tenant: str | None,
              machine: str | None = None, path: Path | None = None) -> str:
    """Create a token, store its hash, and return the token (shown once)."""
    path = path or tokens_path()
    with _editing(path):
        return _add_token(name, scopes, tenant, machine, path)


def _add_token(name: str, scopes: list[str], tenant: str | None,
               machine: str | None, path: Path) -> str:
    tokens = _read_raw(path)
    if any(t.get("name") == name for t in tokens):
        raise TokenConfigError(f"a token named {name!r} already exists; revoke it first")
    token = new_token()
    entry: dict = {"name": name, "sha256": digest(token).hex(),
                   "scope": sorted(set(scopes)), "tenant": tenant,
                   "created": _today()}
    if machine:
        entry["machine"] = machine
    _parse_entry(entry, "new token")  # same validation as on load
    _write_file(path, [*tokens, entry])
    return token


def _today() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


def rotate_token(name: str, path: Path | None = None) -> str | None:
    """Give a token a new secret, keeping its name, scopes, tenant and
    machine, and return the new token (shown once). The old secret stops
    working as soon as the file is replaced: a running server re-reads it.
    None when there is no such token."""
    path = path or tokens_path()
    with _editing(path):
        return _rotate_token(name, path)


def _rotate_token(name: str, path: Path) -> str | None:
    tokens = _read_raw(path)
    for i, entry in enumerate(tokens):
        if entry.get("name") == name:
            token = new_token()
            updated = {**entry, "sha256": digest(token).hex(), "rotated": _today()}
            _parse_entry(updated, "rotated token")
            _write_file(path, [*tokens[:i], updated, *tokens[i + 1:]])
            return token
    return None


def revoke_token(name: str, path: Path | None = None) -> bool:
    path = path or tokens_path()
    with _editing(path):
        tokens = _read_raw(path)
        kept = [t for t in tokens if t.get("name") != name]
        if len(kept) == len(tokens):
            return False
        _write_file(path, kept)
        return True


def list_tokens(path: Path | None = None) -> list[dict]:
    """Names, scopes, tenants, machines and key age; never the hashes.

    ``age_days`` counts from the last rotation (or creation). A token made
    before either was recorded has no age: rotate it to start the clock.
    """
    import datetime

    today = datetime.datetime.now(datetime.timezone.utc).date()
    out = []
    for t in _read_raw(path or tokens_path()):
        entry = {k: t.get(k) for k in ("name", "scope", "tenant", "machine",
                                       "created", "rotated")}
        since = t.get("rotated") or t.get("created")
        try:
            entry["age_days"] = (today - datetime.date.fromisoformat(since)).days
        except (TypeError, ValueError):
            entry["age_days"] = None
        out.append(entry)
    return out
