"""TokenStore change detection and fail-closed reloads (M1, item 8).

No MCP SDK needed: the store is exercised directly on synthetic token files.
"""
from __future__ import annotations

import json
import os

import pytest

from agent_history import mcp_auth

POSIX = os.name != "nt"
posix_only = pytest.mark.skipif(not POSIX, reason="POSIX modes and owners")

OLD = "ahmcp_" + "o" * 40
NEW = "ahmcp_" + "n" * 40  # same length: same file size on replace
ENV = "e" * 40


def write(path, token, *, name="router-read", mode=0o600):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps({"tokens": [{
        "name": name, "sha256": mcp_auth.digest(token).hex(),
        "scope": ["read"], "tenant": None, "created": "2026-10-01"}]}) + "\n")
    if POSIX:
        tmp.chmod(mode)
    os.replace(tmp, path)


@pytest.fixture
def path(tmp_path, monkeypatch):
    for var in ("AGENT_HISTORY_MCP_READ_TOKEN", "AGENT_HISTORY_MCP_WRITE_TOKEN",
                "AGENT_HISTORY_MCP_TENANT", "AGENT_HISTORY_HUB"):
        monkeypatch.delenv(var, raising=False)
    p = tmp_path / "tokens.json"
    write(p, OLD)
    return p


def hub_store(path):
    return mcp_auth.TokenStore(path, use_env=False, fail_closed=True)


def test_hub_mode_comes_from_the_environment(path, monkeypatch):
    assert mcp_auth.TokenStore(path, use_env=False).fail_closed is False
    monkeypatch.setenv("AGENT_HISTORY_HUB", "1")
    assert mcp_auth.TokenStore(path, use_env=False).fail_closed is True


@pytest.mark.parametrize("fail_closed", [True, False])
def test_atomic_replace_with_the_same_mtime_is_noticed(path, fail_closed):
    store = mcp_auth.TokenStore(path, use_env=False, fail_closed=fail_closed)
    assert store.authenticate(OLD)
    before = path.stat()
    write(path, NEW)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert store.authenticate(OLD) is None
    assert store.authenticate(NEW).name == "router-read"


def test_corrupt_file_locks_everyone_out_on_a_hub(path):
    store = hub_store(path)
    assert store.authenticate(OLD)
    path.write_text("{not json")
    assert store.authenticate(OLD) is None
    assert store.authenticate(OLD) is None  # stays out, re-checked each call
    write(path, NEW)
    assert store.authenticate(NEW) and store.authenticate(OLD) is None


def test_corrupt_file_keeps_the_last_good_set_off_hub(path):
    store = mcp_auth.TokenStore(path, use_env=False, fail_closed=False)
    path.write_text("{not json")
    assert store.authenticate(OLD), "single-user setups keep today's behaviour"
    write(path, NEW)
    assert store.authenticate(NEW) and store.authenticate(OLD) is None


def test_corrupt_file_with_the_same_size_and_mtime(path):
    store = hub_store(path)
    before = path.stat()
    path.write_bytes(b"x" * before.st_size)  # in place: same inode
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino, before.st_size, before.st_mtime_ns)
    # No metadata sleep: on Windows ctime is the creation time and never
    # moves, so only the content tells this rewrite apart.
    assert store.authenticate(OLD) is None


@posix_only
@pytest.mark.parametrize("mode", [0o644, 0o640, 0o660, 0o606])
def test_unsafe_permissions_lock_everyone_out_on_a_hub(path, mode):
    store = hub_store(path)
    assert store.authenticate(OLD)
    path.chmod(mode)
    assert store.authenticate(OLD) is None
    path.chmod(0o600)
    assert store.authenticate(OLD)


@posix_only
def test_wrong_owner_locks_everyone_out_on_a_hub(path, monkeypatch):
    store = hub_store(path)
    assert store.authenticate(OLD)
    uid = path.stat().st_uid
    monkeypatch.setattr(os, "geteuid", lambda: uid + 1)
    write(path, OLD)  # a new file the server's user does not own
    assert store.authenticate(OLD) is None
    monkeypatch.setattr(os, "geteuid", lambda: uid)
    write(path, OLD)
    assert store.authenticate(OLD)


@posix_only
@pytest.mark.skipif(POSIX and os.geteuid() == 0, reason="root reads anything")
def test_read_error_locks_everyone_out_on_a_hub(path):
    store = hub_store(path)
    path.chmod(0o000)
    try:
        assert store.authenticate(OLD) is None
    finally:
        path.chmod(0o600)
    assert store.authenticate(OLD)


def test_removed_file_revokes_its_tokens(path):
    store = hub_store(path)
    assert store.authenticate(OLD)
    path.unlink()
    assert store.authenticate(OLD) is None
    write(path, OLD)
    assert store.authenticate(OLD)


@posix_only
def test_a_hub_failure_also_drops_environment_tokens(path, monkeypatch):
    monkeypatch.setenv("AGENT_HISTORY_MCP_READ_TOKEN", ENV)
    store = mcp_auth.TokenStore(path, fail_closed=True)
    assert store.authenticate(ENV) and store.authenticate(OLD)
    path.chmod(0o644)
    assert store.authenticate(ENV) is None and store.authenticate(OLD) is None
    path.chmod(0o600)
    assert store.authenticate(ENV) and store.authenticate(OLD)


def test_an_invalid_file_at_start_still_refuses_to_start(path):
    path.write_text("{not json")
    with pytest.raises(mcp_auth.TokenConfigError):
        hub_store(path)
