"""Path and environment resolution — the single source of truth.

Every path the tool touches is resolved here, so nothing else in the codebase
needs to know where things live. Each `AGENT_HISTORY_*` variable falls back to
the legacy `CLAUDE_HISTORY_*` name (with a one-time deprecation warning) so
existing installs keep working across the rename.
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import re
import socket
import sys
from pathlib import Path

WINDOWS = os.name == "nt"

APP_NAME = "agent-history"

# Windows profile directories that never contain a real user's sessions.
_WSL_SKIP = {"Default", "Default User", "Public", "All Users", "desktop.ini"}

_warned: set[str] = set()


def _env(name: str, default: str | None = None) -> str | None:
    """Read AGENT_HISTORY_FOO, falling back to the legacy CLAUDE_HISTORY_FOO."""
    value = os.environ.get(name)
    if value is not None:
        return value

    legacy = name.replace("AGENT_HISTORY_", "CLAUDE_HISTORY_", 1)
    if legacy != name:
        value = os.environ.get(legacy)
        if value is not None:
            if legacy not in _warned:
                _warned.add(legacy)
                print(
                    f"warning: ${legacy} is deprecated; rename it to ${name}",
                    file=sys.stderr,
                )
            return value
    return default


def data_home() -> Path:
    """Directory holding the index, log, and run-state files."""
    explicit = _env("AGENT_HISTORY_HOME")
    if explicit:
        return Path(explicit).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg).expanduser() / APP_NAME
    if WINDOWS:
        # %LOCALAPPDATA% is where per-machine application data belongs on
        # Windows; ~/.local/share would be a Unix habit imported badly.
        local = os.environ.get("LOCALAPPDATA")
        if local:
            return Path(local) / APP_NAME
    return Path.home() / ".local/share" / APP_NAME


def ensure_data_home() -> Path:
    """Create the data directory owner-only.

    The index holds the full text of every indexed conversation — the same
    content the agents themselves store at 0600. Creating it under the default
    0022 umask would leave it 0755/0644 and readable by every local account, so
    the mode is set explicitly rather than left to the umask.
    """
    path = data_home()
    path.mkdir(parents=True, exist_ok=True)
    if not WINDOWS:
        try:
            path.chmod(0o700)
        except OSError:
            pass
    return path


def secure_file(path: Path) -> None:
    """Restrict a file we created to owner-only access.

    POSIX only. Windows has no equivalent mode bits, so the index inherits the
    directory's ACL there — see the README's privacy section.
    """
    if WINDOWS:
        return
    try:
        if path.exists():
            path.chmod(0o600)
    except OSError:
        pass


def db_path() -> Path:
    return data_home() / "index.db"


def log_path() -> Path:
    return data_home() / "index.log"


def stamp_path() -> Path:
    return data_home() / ".last-index"


def lock_path() -> Path:
    return data_home() / ".index.lock"


def ship_lock_path() -> Path:
    return data_home() / ".ship.lock"


def sync_lock_path() -> Path:
    return data_home() / ".sync.lock"


def sync_stamp_path() -> Path:
    """Its mtime is when the last `sync` pass started (the debounce clock)."""
    return data_home() / ".last-sync"


def dirty_dir() -> Path:
    """Spool of transcripts a hook reported as changed, one file each."""
    return data_home() / "dirty"


def sync_log_path() -> Path:
    return data_home() / "sync.log"


def env_file() -> Path:
    """Where the shipper's settings live (the same file the cron/systemd
    units read): $AGENT_HISTORY_ENV_FILE or ~/.config/agent-history/env."""
    explicit = os.environ.get("AGENT_HISTORY_ENV_FILE")
    if explicit:
        return Path(explicit).expanduser()
    return Path.home() / ".config" / APP_NAME / "env"


def load_env_file() -> None:
    """Fill unset variables from the env file. A Claude Code hook starts with
    the editor's environment, not the shell's, so the detached syncer needs
    this to find the hub. Never overrides what is already set; never raises."""
    try:
        text = env_file().read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key.startswith("AGENT_HISTORY_") or key == "OLLAMA_URL":
            os.environ.setdefault(key, value)


# The destination named by AGENT_HISTORY_HUB_INGEST. Its state keeps the
# layout every release before per-destination state used (``ship.db`` and
# ``outbox/``), so an existing machine upgrades with nothing to move and
# nothing to re-send.
SSH_DESTINATION = "ssh"


def _dest_suffix(dest: str | None) -> str:
    if dest in (None, SSH_DESTINATION):
        return ""
    if not DESTINATION_NAME.match(dest):
        raise ValueError(f"invalid destination name: {dest!r}")
    return f"-{dest}"


def ship_state_path(dest: str | None = None) -> Path:
    """What `ship` has already sent to ``dest`` (hashes, backfill watermark,
    receipts). The ssh destination (and ``None``) keeps ``ship.db``; any
    other destination has ``ship-<name>.db`` beside it, so the backups that
    copy every ``*.db`` in the data home cover it too."""
    return data_home() / f"ship{_dest_suffix(dest)}.db"


def outbox_dir(dest: str | None = None) -> Path:
    """Batches written by `ship` for ``dest`` and not yet uploaded:
    ``outbox/`` for the ssh destination, ``outbox-<name>/`` for others."""
    return data_home() / f"outbox{_dest_suffix(dest)}"


def jobs_dir() -> Path:
    """Where the claude -p job runner keeps one directory per job
    (``<jobs>/<job_id>/job.json`` and ``transcript.jsonl``)."""
    raw = (_env("AGENT_HISTORY_JOBS_DIR", "") or "").strip()
    return Path(raw).expanduser() if raw else Path("/var/lib/claude-jobs/jobs")


def machine_id() -> str:
    """Name of this machine in a shared index: $AGENT_HISTORY_MACHINE or the
    short hostname. Kept to filename-safe characters because the hub uses the
    shipper's name as a directory."""
    raw = (_env("AGENT_HISTORY_MACHINE", "") or "").strip()
    if not raw:
        raw = socket.gethostname().split(".")[0]
    return re.sub(r"[^A-Za-z0-9._-]", "-", raw).strip(".-") or "unknown"


def _truthy(name: str) -> bool:
    return (_env(name, "") or "").strip().lower() in {"1", "true", "yes", "on"}


def hub_ingest() -> str | None:
    """rsync destination `ship` uploads to, e.g. ``ahub@host:``. The hub forces
    the directory (rrsync), so the remote path is relative and usually empty."""
    return (_env("AGENT_HISTORY_HUB_INGEST", "") or "").strip() or None


def hub_key() -> str | None:
    """Optional ssh identity file for uploads."""
    return (_env("AGENT_HISTORY_HUB_KEY", "") or "").strip() or None


DESTINATION_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_URL_PREFIX = "AGENT_HISTORY_HUB_URL"


class DestinationError(ValueError):
    """The shipping destinations are configured inconsistently."""


@dataclasses.dataclass(frozen=True)
class Destination:
    """Somewhere `ship` sends batches, with its own outbox and state.

    ``kind`` is ``ssh`` (rsync over ssh, AGENT_HISTORY_HUB_INGEST) or
    ``http`` (POST /v1/batches to a local manager such as ``shull serve``).
    The bearer token is never held here, only the path of the file it is
    read from at send time."""
    name: str
    kind: str
    target: str                       # rsync destination or base URL
    key: str | None = None            # ssh identity file (ssh)
    token_file: str | None = None     # bearer token file (http)
    host: str | None = None           # exact Host header (http)


def destinations() -> list[Destination]:
    """Every configured destination, ssh first.

    - ``AGENT_HISTORY_HUB_INGEST`` (+ ``AGENT_HISTORY_HUB_KEY``): the ssh
      destination, named ``ssh``.
    - ``AGENT_HISTORY_HUB_URL`` (+ ``AGENT_HISTORY_HUB_TOKEN_FILE``,
      optional ``AGENT_HISTORY_HUB_HOST``): an http destination named
      ``hub``.
    - ``AGENT_HISTORY_HUB_URL_<NAME>`` (+ ``..._TOKEN_FILE_<NAME>``,
      ``..._HOST_<NAME>``): more http destinations, named ``<name>``
      lower-cased with ``_`` as ``-``.

    Raises DestinationError on a bad name, a duplicate, or an http
    destination without a token file: shipping fails closed rather than
    guessing."""
    out: list[Destination] = []
    ingest = hub_ingest()
    if ingest:
        out.append(Destination(SSH_DESTINATION, "ssh", ingest, key=hub_key()))
    suffixes = [""] + sorted(
        k[len(_URL_PREFIX) + 1:] for k in os.environ
        if k.startswith(_URL_PREFIX + "_") and len(k) > len(_URL_PREFIX) + 1)
    seen = {d.name for d in out}
    for suffix in suffixes:
        tail = f"_{suffix}" if suffix else ""
        url = (_env(_URL_PREFIX + tail, "") or "").strip()
        if not url:
            continue
        name = suffix.lower().replace("_", "-") if suffix else "hub"
        if name == SSH_DESTINATION or not DESTINATION_NAME.match(name):
            raise DestinationError(
                f"{_URL_PREFIX}{tail}: destination name {name!r} is not allowed "
                "(lower-case letters, digits and '-', not 'ssh')")
        if name in seen:
            raise DestinationError(f"{_URL_PREFIX}{tail}: destination {name!r} "
                                   "is configured twice")
        seen.add(name)
        token = (_env(f"AGENT_HISTORY_HUB_TOKEN_FILE{tail}", "") or "").strip()
        if not token:
            raise DestinationError(
                f"{_URL_PREFIX}{tail} is set but AGENT_HISTORY_HUB_TOKEN_FILE{tail} "
                "is not (the path of a 0600 file holding the bearer token)")
        host = (_env(f"AGENT_HISTORY_HUB_HOST{tail}", "") or "").strip() or None
        out.append(Destination(name, "http", url, token_file=token, host=host))
    return out


@dataclasses.dataclass(frozen=True)
class ReadHub:
    """The http hub that ``search`` and ``show`` read from: the default
    destination's URL and Host, with its own read token (the ingest token in
    AGENT_HISTORY_HUB_TOKEN_FILE is refused on read routes, and the other way
    round). Only the path of the token file is held here."""
    url: str
    token_file: str
    host: str | None = None


def read_hub() -> ReadHub | None:
    """The http hub to read from, when ``AGENT_HISTORY_HUB_URL`` and
    ``AGENT_HISTORY_HUB_READ_TOKEN_FILE`` are both set (optional
    ``AGENT_HISTORY_HUB_HOST``). Named destinations (``..._URL_<NAME>``) are
    for shipping only. When this is set it wins over AGENT_HISTORY_REMOTE
    (ssh) for reading; shipping is unaffected."""
    url = (_env(_URL_PREFIX, "") or "").strip()
    token = (_env("AGENT_HISTORY_HUB_READ_TOKEN_FILE", "") or "").strip()
    if not url or not token:
        return None
    host = (_env("AGENT_HISTORY_HUB_HOST", "") or "").strip() or None
    return ReadHub(url, token, host)


def ship_policy_var(dest: str | None = None) -> str:
    """The variable naming a ship policy file: AGENT_HISTORY_SHIP_POLICY
    (every http destination), or AGENT_HISTORY_SHIP_POLICY_<NAME> for one
    destination (``ssh`` -> ``..._SSH``, ``work-2`` -> ``..._WORK_2``)."""
    base = "AGENT_HISTORY_SHIP_POLICY"
    return f"{base}_{dest.upper().replace('-', '_')}" if dest else base


def ship_policy_path(dest: str | None = None) -> Path | None:
    """The ship policy file from ``ship_policy_var(dest)``, if set."""
    raw = (_env(ship_policy_var(dest), "") or "").strip()
    return Path(raw).expanduser() if raw else None


def hub_mode() -> bool:
    """This install is the hub: only the inbox is indexed, redaction forced."""
    return _truthy("AGENT_HISTORY_HUB")


def inbox_dir() -> Path | None:
    """Where shippers' batches land, as ``<inbox>/<machine>/*.jsonl``."""
    raw = (_env("AGENT_HISTORY_INBOX", "") or "").strip()
    return Path(raw).expanduser() if raw else None


_TENANT = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")


def valid_tenant(name: str) -> bool:
    return bool(_TENANT.match(name))


def tenants_root() -> Path:
    """Directory holding one data home per tenant on a multi-tenant hub."""
    raw = (_env("AGENT_HISTORY_TENANTS", "") or "").strip()
    return Path(raw).expanduser() if raw else Path.home() / "tenants"


def tenant_dir(name: str) -> Path:
    """The data home of tenant ``name`` — the only way a tenant name becomes a
    path, so the name is validated and the result must sit directly under the
    tenants root."""
    if not valid_tenant(name):
        raise ValueError(f"invalid tenant name {name!r}")
    root = tenants_root().resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise ValueError(f"invalid tenant name {name!r}")
    return path


@contextlib.contextmanager
def tenant_home(name: str):
    """Point every data path at one tenant's index for the duration.

    One index file per tenant, not a tenant column: separation is structural,
    so a bug in a query cannot cross tenants because the other tenant's
    database is never opened.
    """
    path = tenant_dir(name)
    previous = os.environ.get("AGENT_HISTORY_HOME")
    os.environ["AGENT_HISTORY_HOME"] = str(path)
    try:
        yield path
    finally:
        if previous is None:
            os.environ.pop("AGENT_HISTORY_HOME", None)
        else:
            os.environ["AGENT_HISTORY_HOME"] = previous


def remote_url() -> str | None:
    """``ssh://user@host[:port]`` of the hub to search, if configured."""
    return (_env("AGENT_HISTORY_REMOTE", "") or "").strip() or None


def remote_key() -> str | None:
    """Optional ssh identity file for hub searches."""
    return (_env("AGENT_HISTORY_REMOTE_KEY", "") or "").strip() or None


def ollama_url() -> str:
    return os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")


def model() -> str:
    return _env("AGENT_HISTORY_MODEL", "nomic-embed-text")


def allow_remote() -> bool:
    """Whether sending transcript text to a non-loopback endpoint is permitted."""
    flag = _env("AGENT_HISTORY_ALLOW_REMOTE", "")
    return flag.strip().lower() in {"1", "true", "yes"}


def claude_projects_dir() -> Path:
    explicit = _env("AGENT_HISTORY_PROJECTS")
    if explicit:
        return Path(explicit).expanduser()
    return Path.home() / ".claude/projects"


# Claude Code config profiles: ~/.claude by default, ~/.claude-<name> for any
# other account (CLAUDE_CONFIG_DIR=~/.claude-org). Each keeps its own projects/.
CLAUDE_PROFILE_MARKER = ".claude*/projects"


def _profiles_in(home: Path, marker: str) -> list[Path]:
    """Every directory under `home` matching a profile marker glob, sorted,
    so the default profile (.claude, .codex) comes before .claude-<name>."""
    try:
        return sorted(p for p in home.glob(marker) if p.is_dir())
    except OSError:
        return []


def _claude_profiles_in(home: Path) -> list[Path]:
    """Every <home>/.claude*/projects directory, ~/.claude first."""
    return _profiles_in(home, CLAUDE_PROFILE_MARKER)


_FILE_ATTRIBUTE_REPARSE_POINT = 0x400


def _is_link(p: Path) -> bool:
    """A symlink, or on Windows a directory junction (which is_symlink()
    does not report, and os.path.isjunction only exists from 3.12)."""
    if p.is_symlink():
        return True
    if sys.platform == "win32":
        attrs = getattr(os.lstat(p), "st_file_attributes", 0)
        return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)
    return False


def _via_link(d: Path) -> bool:
    """True when the profile root or its home (``sessions`` or ``.codex-x``)
    is itself a symlink or junction, i.e. this spelling is an alias."""
    try:
        return _is_link(d) or _is_link(d.parent)
    except OSError:
        return False


def _names_profile(d: Path, prefix: str | None) -> bool:
    """Whether this spelling's home is a profile name (.codex, .codex-boat),
    the part the profile label is read from."""
    if prefix is None:
        return False
    home = d.parent.name
    return home == prefix or home.startswith(prefix + "-")


def _unique_dirs(dirs: list[Path], prefix: str | None = None) -> list[Path]:
    """The existing directories in `dirs`, one per resolved path, so a profile
    reached through a symlink is read once.

    The spelling kept decides the stored origin, and so the profile label
    read from it. Preferred, in order: one whose home is a profile name
    (`prefix`, e.g. ".codex"), so ~/.codex-boat beats the /data/codex-boat
    it links to; then one that is not an alias, so ~/.codex-boat beats
    ~/.codex-alias; then the first seen."""
    def rank(d: Path) -> tuple[bool, bool]:
        return (_names_profile(d, prefix), not _via_link(d))

    chosen: dict[Path, Path] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        try:
            key = d.resolve()
        except OSError:
            key = d
        if key not in chosen or rank(d) > rank(chosen[key]):
            chosen[key] = d
    return list(chosen.values())


def claude_profile_dirs(_users_dir: Path | None = None) -> list[Path]:
    """Transcript roots for every Claude Code config profile on this machine.

    That is ~/.claude/projects, ~/.claude-<name>/projects for each other
    profile, $CLAUDE_CONFIG_DIR/projects when it points elsewhere, and the
    same .claude*/projects set in the WSL Windows profile. Only existing
    directories are returned, de-duplicated by resolved path.

    $AGENT_HISTORY_PROJECTS replaces the local discovery (home glob and
    $CLAUDE_CONFIG_DIR) with the one directory it names; the Windows side is
    still scanned unless AGENT_HISTORY_NO_WSL is set, as before.

    `_users_dir` is passed through to `wsl_windows_homes` for tests.
    """
    if _env("AGENT_HISTORY_PROJECTS"):
        dirs = [claude_projects_dir()]
    else:
        dirs = _claude_profiles_in(Path.home())
        config_dir = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
        if config_dir:
            dirs.append(Path(config_dir).expanduser() / "projects")
    for home in wsl_windows_homes(_users_dir, marker=CLAUDE_PROFILE_MARKER):
        dirs += _claude_profiles_in(home)
    return _unique_dirs(dirs, prefix=".claude")


def strict_path() -> Path:
    """Presence enables strict/compliance mode."""
    return data_home() / "strict.on"


def strict_enabled() -> bool:
    """Compliance posture for regulated (e.g. CUI) work.

    In strict mode injection defaults OFF and, when explicitly enabled,
    retrieves only from the current project (same cwd) — closing the
    cross-project injection path. Storage-at-rest controls still apply;
    strict mode narrows behaviour, it does not make the index not-sensitive.
    Set with `AGENT_HISTORY_STRICT=1` or `agent-history strict on`.
    """
    env = (_env("AGENT_HISTORY_STRICT", "") or "").strip().lower()
    if env in {"1", "true", "yes"}:
        return True
    if env in {"0", "false", "no"}:
        return False
    return strict_path().exists()


def redact_enabled() -> bool:
    """Secret redaction for the local index.

    Off by default: on a single machine the index is often the only place a
    credential can still be found, and recalling it is a feature. On with
    `AGENT_HISTORY_REDACT=on`, or implied by strict mode. Anything that leaves
    the machine (bundles, a hub) is redacted regardless of this setting; the
    hub itself never indexes anything unredacted.
    """
    if hub_mode():
        return True
    env = (_env("AGENT_HISTORY_REDACT", "") or "").strip().lower()
    if env in {"1", "on", "true", "yes"}:
        return True
    if env in {"0", "off", "false", "no"}:
        return False
    if env and "AGENT_HISTORY_REDACT" not in _warned:
        # A typo here would silently leave secrets in the index.
        _warned.add("AGENT_HISTORY_REDACT")
        print(f"agent-history: AGENT_HISTORY_REDACT={env!r} not recognised; "
              "use on or off", file=sys.stderr)
    return strict_enabled()


def inject_off_path() -> Path:
    """Presence disables injection. Absence = on (the default)."""
    return data_home() / "inject.off"


def inject_env_override() -> bool | None:
    """The `AGENT_HISTORY_INJECT` override, or None if unset.

    When set it wins over the saved markers — so callers that change markers
    can tell the user the change won't take effect until the env var is unset.
    """
    env = (_env("AGENT_HISTORY_INJECT", "") or "").strip().lower()
    if env in {"1", "true", "yes"}:
        return True
    if env in {"0", "false", "no"}:
        return False
    return None


def inject_marker_pref() -> bool:
    """What the saved markers say, ignoring the env override.

    Normal mode is default-on (off-marker disables); strict mode is
    default-off (on-marker enables) — injecting cross-context is exactly what
    strict guards against, so it must be turned on deliberately there.
    """
    if strict_enabled():
        return inject_on_path().exists()
    return not inject_off_path().exists()


def inject_enabled() -> bool:
    """Effective injection state: env override if set, else the marker."""
    override = inject_env_override()
    return override if override is not None else inject_marker_pref()


def inject_on_path() -> Path:
    """Presence enables injection under strict mode (default-off there)."""
    return data_home() / "inject.on"


def inject_max_distance() -> float:
    """Reject retrieved chunks farther than this L2 distance from the prompt.

    Calibrated on a mature nomic-embed-text index: on-topic top hits measured
    14-16, nonsense prompts ~20. Other embedding models scale differently —
    recalibrate when changing AGENT_HISTORY_MODEL.
    """
    raw = _env("AGENT_HISTORY_INJECT_MAX_DIST", "17.0") or "17.0"
    try:
        return float(raw)
    except ValueError:
        return 17.0


def _span_env(name: str) -> float | None:
    """Seconds in a span such as ``90d`` from an environment variable; None
    when unset or unreadable (a hook must not fail on a typo)."""
    from . import timeaxis

    raw = (_env(name, "") or "").strip()
    if not raw or raw.lower() in ("0", "off", "none"):
        return None
    try:
        return timeaxis.parse_span(raw)
    except timeaxis.TimeError:
        return None


def inject_recency() -> float | None:
    """Half-life, in seconds, that reorders injection candidates toward
    recent ones ($AGENT_HISTORY_INJECT_RECENCY, e.g. ``90d``). Off by default:
    which chunks may be injected is still decided by the distance cutoff."""
    return _span_env("AGENT_HISTORY_INJECT_RECENCY")


def inject_max_age() -> float | None:
    """Never inject a chunk older than this ($AGENT_HISTORY_INJECT_MAX_AGE,
    e.g. ``365d``). Off by default."""
    return _span_env("AGENT_HISTORY_INJECT_MAX_AGE")


def inject_cross_distance() -> float:
    """Tighter cutoff for chunks OUTSIDE the current directory/project.

    Injection prefers the current directory: same-directory chunks pass
    `inject_max_distance()`, but a chunk from another project must clear this
    stricter bar to ride into an unrelated prompt — "near-exact only." On the
    same nomic-embed-text calibration (on-topic top hits 14-16), the 14.0
    default admits only strong cross-project matches. Should be <= the main
    cutoff; recalibrate with the model.
    """
    raw = _env("AGENT_HISTORY_INJECT_CROSS_DIST", "14.0") or "14.0"
    try:
        return min(float(raw), inject_max_distance())
    except ValueError:
        return min(14.0, inject_max_distance())


# Codex CLI homes: ~/.codex by default, ~/.codex-<name> for any other account
# (CODEX_HOME=~/.codex-boat). Each keeps its own sessions/. T3 Code's "shadow
# home" instead makes ~/.codex-<name>/sessions a symlink into ~/.codex/sessions,
# which de-duplication by resolved path collapses to the one ~/.codex root.
CODEX_PROFILE_MARKER = ".codex*/sessions"


def codex_session_dirs(_users_dir: Path | None = None) -> list[Path]:
    """Rollout roots for every Codex CLI home on this machine.

    That is ~/.codex/sessions, ~/.codex-<name>/sessions for each other
    account, $CODEX_HOME/sessions when it points elsewhere, and the same
    .codex*/sessions set in the WSL Windows profile. Only existing
    directories are returned, de-duplicated by resolved path.

    $AGENT_HISTORY_CODEX replaces all of it with the directories it names
    (os.pathsep-separated), e.g. to pick one Windows account from WSL when
    several have Codex sessions.

    `_users_dir` is passed through to `wsl_windows_homes` for tests.
    """
    explicit = _env("AGENT_HISTORY_CODEX")
    if explicit:
        return [Path(p).expanduser() for p in explicit.split(os.pathsep) if p.strip()]
    dirs = _profiles_in(Path.home(), CODEX_PROFILE_MARKER)
    codex_home = os.environ.get("CODEX_HOME", "").strip()
    if codex_home:
        dirs.append(Path(codex_home).expanduser() / "sessions")
    # Select the Windows profile by the Codex marker, not the Claude one — a
    # profile that only ever ran Codex (or only a second Codex account) must
    # still be discoverable.
    for home in wsl_windows_homes(
            _users_dir, marker=CODEX_PROFILE_MARKER,
            override=("AGENT_HISTORY_CODEX",
                      "~/.codex/sessions:/mnt/c/Users/<you>/.codex/sessions")):
        dirs += _profiles_in(home, CODEX_PROFILE_MARKER)
    return _unique_dirs(dirs, prefix=".codex")


def opencode_db_paths() -> list[Path]:
    """OpenCode stores everything in one SQLite file under its data dir."""
    explicit = _env("AGENT_HISTORY_OPENCODE_DB")
    if explicit:
        return [Path(explicit).expanduser()]
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local/share"
    return [base / "opencode/opencode.db"]


def hermes_state_dbs(_users_dir: Path | None = None) -> list[Path]:
    """Hermes keeps one state.db per profile (~/.hermes, ~/.hermes-<profile>).

    Its sessions/ directories hold only a gateway routing index — the
    transcripts live exclusively in these SQLite files. T3 Code runs Hermes
    with HERMES_HOME=C:\\Users\\<you>\\.hermes-t3, so the Windows profile
    (seen from WSL) is searched for ``.hermes*`` homes too.
    """
    explicit = _env("AGENT_HISTORY_HERMES_DIRS")
    if explicit:
        homes = [Path(p).expanduser() for p in explicit.split(os.pathsep) if p.strip()]
    else:
        homes = sorted(Path.home().glob(".hermes*"))
        for win in wsl_windows_homes(_users_dir, marker=".hermes*"):
            homes += sorted(win.glob(".hermes*"))
    return [home / "state.db" for home in homes if (home / "state.db").is_file()]


def grok_session_dirs() -> list[Path]:
    """Grok CLI session roots: $GROK_HOME or ~/.grok, plus the WSL Windows side.

    Only the sessions/ tree is ever read; auth.json and the rest of the grok
    home hold credentials and are never opened.
    """
    explicit = _env("AGENT_HISTORY_GROK_DIRS")
    if explicit:
        return [Path(p).expanduser() for p in explicit.split(os.pathsep) if p.strip()]
    base = os.environ.get("GROK_HOME", "").strip()
    dirs = [(Path(base).expanduser() if base else Path.home() / ".grok") / "sessions"]
    dirs += [home / ".grok/sessions"
             for home in wsl_windows_homes(marker=".grok/sessions")]
    return dirs


def gemini_cli_dirs() -> list[Path]:
    """Gemini CLI state roots (~/.gemini/tmp/<project>/chats/*.jsonl)."""
    explicit = _env("AGENT_HISTORY_GEMINI_DIRS")
    if explicit:
        return [Path(p).expanduser() for p in explicit.split(os.pathsep) if p.strip()]
    dirs = [Path.home() / ".gemini/tmp"]
    dirs += [home / ".gemini/tmp" for home in wsl_windows_homes(marker=".gemini/tmp")]
    return dirs


def t3_state_dbs() -> list[Path]:
    """T3 Code's thread stores: ~/.t3/userdata/statev2.sqlite, plus Windows."""
    explicit = _env("AGENT_HISTORY_T3_DBS")
    if explicit:
        return [Path(p).expanduser() for p in explicit.split(os.pathsep) if p.strip()]
    dbs = [Path.home() / ".t3/userdata/statev2.sqlite"]
    dbs += [home / ".t3/userdata/statev2.sqlite"
            for home in wsl_windows_homes(marker=".t3/userdata")]
    return dbs


def openclaw_dirs() -> list[Path]:
    """OpenClaw state roots (~/.openclaw), holding agents/*/sessions JSONL."""
    explicit = _env("AGENT_HISTORY_OPENCLAW_DIRS")
    if explicit:
        return [Path(p).expanduser() for p in explicit.split(os.pathsep) if p.strip()]
    return [Path.home() / ".openclaw"]


def docs_dirs_file() -> Path:
    """Persisted docs roots, one per line — managed by `agent-history docs`.

    Hook processes do not reliably inherit shell exports (Windows
    especially), so a file in the data directory is the sturdier home for
    this setting; the env var still works and is merged in first.
    """
    return data_home() / "docs-dirs"


def docs_dirs() -> list[Path]:
    """Documentation trees to index — opt-in only, nothing is auto-detected.

    A docs tree could live anywhere, and guessing would mean reading
    directories the user never offered. Union of $AGENT_HISTORY_DOCS_DIRS
    (os.pathsep-separated) and the roots added with `agent-history docs add`.
    """
    raw = _env("AGENT_HISTORY_DOCS_DIRS", "")
    dirs = [Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip()]
    try:
        lines = docs_dirs_file().read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    dirs += [Path(line).expanduser() for line in lines if line.strip()]
    seen: set[Path] = set()
    out: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def extra_dirs() -> list[Path]:
    """Additional transcript roots.

    Separated by os.pathsep — ':' on Unix, ';' on Windows. Splitting on ':'
    everywhere would tear 'C:\\Users\\me' in half.
    """
    raw = _env("AGENT_HISTORY_EXTRA_DIRS", "")
    return [Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip()]


def wsl_enabled() -> bool:
    """Whether to look for Windows-side transcripts from inside WSL."""
    flag = _env("AGENT_HISTORY_NO_WSL", "")
    return flag.strip().lower() not in {"1", "true", "yes"}


def wsl_windows_homes(_users_dir: Path | None = None,
                      marker: str = ".claude/projects",
                      override: tuple[str, str] | None = None) -> list[Path]:
    """The Windows user profile to index from WSL, if it is unambiguous.

    /mnt/c/Users holds every account on the machine, and WSL cannot reliably
    tell which one belongs to the person running this. Indexing all of them
    would pull other people's conversations into a private index, so a profile
    is auto-selected only when exactly one candidate has transcripts. When
    several do, none is chosen and the caller is told to name one explicitly
    via AGENT_HISTORY_EXTRA_DIRS.

    `marker` is the per-agent directory that identifies a candidate profile —
    each adapter passes its own, so a profile that only ever ran one agent is
    still found by that agent's adapter. It may be a glob (".claude*/projects"),
    so a profile that only has a second Claude account still counts.

    `override` is (variable, example) for an adapter that does not read
    AGENT_HISTORY_EXTRA_DIRS, so the note names a setting that works for it.

    Returns an empty list on native Linux and macOS, where /mnt/c is absent.

    `_users_dir` overrides the profile root; it exists so tests can exercise the
    disambiguation without a real Windows mount.
    """
    if not wsl_enabled():
        return []
    users = _users_dir if _users_dir is not None else Path("/mnt/c/Users")
    if not users.is_dir():
        return []
    try:
        candidates = [
            p
            for p in sorted(users.iterdir())
            if p.is_dir()
            and p.name not in _WSL_SKIP
            and not p.name.startswith("TEMP")
            and _has_marker(p, marker)
        ]
    except OSError:
        return []

    if len(candidates) == 1:
        return candidates
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        var, example = override or ("AGENT_HISTORY_EXTRA_DIRS",
                                    f"/mnt/c/Users/<you>/{marker}")
        print(
            f"note: several Windows profiles have transcripts ({names}); "
            f"skipping them all. Set {var} to the one you want, e.g. {example}",
            file=sys.stderr,
        )
    return []


def _has_marker(home: Path, marker: str) -> bool:
    if any(ch in marker for ch in "*?["):
        return any(p.is_dir() for p in home.glob(marker))
    return (home / marker).is_dir()
