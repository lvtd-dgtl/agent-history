"""Every Codex home (account) is indexed, not just ~/.codex.

A second ChatGPT/Codex account runs with CODEX_HOME=~/.codex-<name>, which
keeps its own sessions/ tree (a standalone home, as on Windows). T3 Code's
"shadow home" instead makes ~/.codex-<name>/sessions a symlink into
~/.codex/sessions, which must be read once, not twice. Search says which
profile a hit came from, the same way it does for Claude Code.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from agent_history import config, index, profiles, recent, search, store
from agent_history.adapters.codex import CodexAdapter, profile_of


@pytest.fixture
def home(isolated_env, monkeypatch):
    """A fake home with Codex discovery turned on.

    conftest pins AGENT_HISTORY_CODEX for every test; discovery only runs
    without that override, so it is removed here.
    """
    h = isolated_env / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))  # Path.home() on Windows
    monkeypatch.delenv("AGENT_HISTORY_CODEX", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    return h


def _rollout(sessions: Path, session_id: str, text: str) -> Path:
    day = sessions / "2026/12/11"
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"rollout-2026-12-11T10-00-00-{session_id}.jsonl"
    entries = [
        {"timestamp": "2026-12-11T10:00:00.000Z", "type": "session_meta",
         "payload": {"id": session_id, "cwd": "/work"}},
        {"timestamp": "2026-12-11T10:01:00.000Z", "type": "response_item",
         "payload": {"type": "message", "role": "user",
                     "content": [{"type": "input_text", "text": text}]}},
    ]
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    return path


def _by_session(records):
    return {r.session_id: r for r in records}


def test_default_and_second_account_are_both_read(home):
    _rollout(home / ".codex/sessions", "main-1", "question asked under the main account")
    _rollout(home / ".codex-boat/sessions", "boat-1", "question asked under the boat account")

    assert CodexAdapter().roots() == [home / ".codex/sessions",
                                      home / ".codex-boat/sessions"]
    got = _by_session(CodexAdapter().records())
    assert set(got) == {"main-1", "boat-1"}
    assert profile_of(got["main-1"].origin) == "codex"
    assert profile_of(got["boat-1"].origin) == "codex-boat"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_shadow_home_symlinked_sessions_are_read_once(home):
    # T3 Code: ~/.codex-boat is a real directory (its own auth.json) whose
    # sessions/ is a symlink into ~/.codex/sessions.
    _rollout(home / ".codex/sessions", "shared-1", "a session reachable through two paths")
    (home / ".codex-boat").mkdir()
    (home / ".codex-boat/auth.json").write_text("{}")
    (home / ".codex-boat/sessions").symlink_to(home / ".codex/sessions",
                                               target_is_directory=True)

    assert config.codex_session_dirs() == [home / ".codex/sessions"]
    got = list(CodexAdapter().records())
    assert [r.session_id for r in got] == ["shared-1"]
    # The real directory wins, so the origin names the default home.
    assert profile_of(got[0].origin) == "codex"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_symlinked_whole_home_is_collapsed(home):
    _rollout(home / ".codex-boat/sessions", "boat-1", "one copy of this should be read")
    (home / ".codex-alias").symlink_to(home / ".codex-boat", target_is_directory=True)

    assert config.codex_session_dirs() == [home / ".codex-boat/sessions"]
    assert len(list(CodexAdapter().records())) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_symlinked_real_home_keeps_its_profile_name(home, isolated_env, monkeypatch):
    # ~/.codex-boat is a symlink to where the data really lives, and
    # CODEX_HOME names that real directory: the label must survive.
    storage = isolated_env / "data/boat-storage"
    _rollout(storage / "sessions", "boat-1", "a session whose home is a symlink")
    (home / ".codex-boat").symlink_to(storage, target_is_directory=True)
    monkeypatch.setenv("CODEX_HOME", str(storage))

    assert config.codex_session_dirs() == [home / ".codex-boat/sessions"]
    got = list(CodexAdapter().records())
    assert [profile_of(r.origin) for r in got] == ["codex-boat"]


@pytest.mark.skipif(sys.platform != "win32", reason="directory junctions are Windows-only")
def test_junction_alias_is_not_preferred(home):
    import _winapi

    _rollout(home / ".codex-boat/sessions", "boat-1", "one copy of this should be read")
    # A junction sorts before the real home and is_symlink() is False for it.
    _winapi.CreateJunction(str(home / ".codex-boat"), str(home / ".codex-alias"))

    assert config.codex_session_dirs() == [home / ".codex-boat/sessions"]
    assert len(list(CodexAdapter().records())) == 1


def test_lookalikes_without_sessions_are_ignored(home):
    (home / ".codex-cache").mkdir()
    (home / ".codex.json").write_text("{}")
    (home / ".codex/sessions").mkdir(parents=True)
    assert config.codex_session_dirs() == [home / ".codex/sessions"]


def test_no_codex_home_at_all(home):
    assert config.codex_session_dirs() == []
    assert not CodexAdapter().available()


def test_codex_home_outside_home_is_picked_up(home, isolated_env, monkeypatch):
    elsewhere = isolated_env / "elsewhere/work-account"
    _rollout(elsewhere / "sessions", "w-1", "a session under a relocated codex home")
    monkeypatch.setenv("CODEX_HOME", str(elsewhere))

    assert config.codex_session_dirs() == [elsewhere / "sessions"]
    got = _by_session(CodexAdapter().records())
    # Indexed, but not named: "work-account/sessions" is not a .codex* home.
    assert profile_of(got["w-1"].origin) is None


def test_codex_home_pointing_at_a_home_profile_is_not_doubled(home, monkeypatch):
    _rollout(home / ".codex-boat/sessions", "boat-1", "only one copy of this should be read")
    monkeypatch.setenv("CODEX_HOME", str(home / ".codex-boat") + os.sep)

    assert config.codex_session_dirs() == [home / ".codex-boat/sessions"]
    assert len(list(CodexAdapter().records())) == 1


def test_explicit_codex_override_wins(home, isolated_env, monkeypatch):
    _rollout(home / ".codex/sessions", "main-1", "must not be read under the override")
    _rollout(home / ".codex-boat/sessions", "boat-1", "must not be read under the override")
    pinned = isolated_env / "pinned"
    _rollout(pinned, "pin-1", "the only rollout that should be read")
    monkeypatch.setenv("AGENT_HISTORY_CODEX", str(pinned))

    assert config.codex_session_dirs() == [pinned]
    assert set(_by_session(CodexAdapter().records())) == {"pin-1"}


def test_explicit_codex_override_takes_a_list(home, isolated_env, monkeypatch):
    first, second = isolated_env / "one", isolated_env / "two"
    _rollout(first, "a-1", "a rollout from the first named root")
    _rollout(second, "b-1", "a rollout from the second named root")
    monkeypatch.setenv("AGENT_HISTORY_CODEX", f"{first}{os.pathsep}{second}")

    assert config.codex_session_dirs() == [first, second]
    assert set(_by_session(CodexAdapter().records())) == {"a-1", "b-1"}


def test_windows_side_finds_every_codex_home(home, isolated_env, monkeypatch):
    users = isolated_env / "Users"
    (users / "Public").mkdir(parents=True)
    (users / "dana/.codex/sessions").mkdir(parents=True)
    # A standalone CODEX_HOME for the second account, as on Windows.
    (users / "dana/.codex-boat/sessions").mkdir(parents=True)
    monkeypatch.delenv("AGENT_HISTORY_NO_WSL", raising=False)

    assert config.codex_session_dirs(_users_dir=users) == [
        users / "dana/.codex/sessions",
        users / "dana/.codex-boat/sessions",
    ]


def test_windows_profile_with_only_a_second_account_is_found(home, isolated_env,
                                                            monkeypatch, capsys):
    users = isolated_env / "Users"
    (users / "dana/.codex-boat/sessions").mkdir(parents=True)
    monkeypatch.delenv("AGENT_HISTORY_NO_WSL", raising=False)

    assert config.codex_session_dirs(_users_dir=users) == [
        users / "dana/.codex-boat/sessions"]
    # A second candidate makes the choice ambiguous, so neither is read...
    (users / "erin/.codex-boat/sessions").mkdir(parents=True)
    capsys.readouterr()
    assert config.codex_session_dirs(_users_dir=users) == []
    # ...and the note names a setting the Codex adapter actually reads.
    note = capsys.readouterr().err
    assert "AGENT_HISTORY_CODEX" in note
    assert "AGENT_HISTORY_EXTRA_DIRS" not in note


@pytest.mark.parametrize("origin, expected", [
    ("/home/u/.codex/sessions/2026/12/11/rollout-x.jsonl", "codex"),
    ("/home/u/.codex-boat/sessions/2026/12/11/rollout-x.jsonl", "codex-boat"),
    ("/mnt/c/Users/me/.codex-boat/sessions/2026/12/11/rollout-x.jsonl", "codex-boat"),
    ("/home/u/sessions/.codex-boat/sessions/2026/01/01/rollout-x.jsonl", "codex-boat"),
    # Shipped from a Windows machine and read on a Linux hub.
    ("C:\\Users\\dana\\.codex-boat\\sessions\\2026\\12\\11\\rollout-x.jsonl", "codex-boat"),
    ("C:\\Users\\dana\\.codex\\sessions\\2026\\12\\11\\rollout-x.jsonl", "codex"),
    ("\\\\nas\\home\\dana\\.codex-boat\\sessions\\2026\\rollout-x.jsonl", "codex-boat"),
    # Drive-less rooted and relative Windows spellings.
    ("\\Users\\dana\\.codex-boat\\sessions\\2026\\rollout-x.jsonl", "codex-boat"),
    (".codex-boat\\sessions\\2026\\12\\11\\rollout-x.jsonl", "codex-boat"),
    # On POSIX a backslash is part of a filename, not a separator.
    ("/home/u/.codex-team\\west/sessions/2026/12/11/rollout-x.jsonl", "codex-team\\west"),
    ("/srv/work-account/sessions/2026/12/11/rollout-x.jsonl", None),
    ("/home/u/.codexrc/sessions/2026/12/11/rollout-x.jsonl", None),
    ("/tmp/custom-root/2026/12/11/rollout-x.jsonl", None),
    ("", None),
])
def test_profile_is_read_from_the_origin_path(origin, expected):
    assert profile_of(origin) == expected


def test_profiles_dispatch_by_agent():
    assert profiles.profile_of("codex", "/h/.codex-boat/sessions/r.jsonl") == "codex-boat"
    assert profiles.profile_of("claude-code", "/h/.claude-org/projects/-w/a.jsonl") == "claude-org"
    # The same path under another agent names no profile.
    assert profiles.profile_of("opencode", "/h/.codex-boat/sessions/r.jsonl") is None
    assert profiles.profile_of(None, None) is None
    assert profiles.tag("codex") == "" and profiles.tag("claude") == ""
    assert profiles.tag("codex-boat") == "[codex-boat]"
    assert profiles.tag(None) == ""


@pytest.mark.skipif(not store.extensions_supported(),
                    reason="this Python cannot load SQLite extensions")
def test_search_and_recent_tell_the_accounts_apart(home, fake_embed, capsys):
    _rollout(home / ".codex/sessions", "main-1", "rotating the staging database password")
    _rollout(home / ".codex-boat/sessions", "boat-1",
             "rotating the staging database password today")
    assert index.run() == 0
    capsys.readouterr()

    rows = search.search_rows("staging database password", k=5, mode="text")
    assert {r["session_id"]: r["profile"] for r in rows} == {
        "main-1": "codex", "boat-1": "codex-boat"}

    by_session = {r["session_id"]: r for r in recent.recent(limit=10)}
    assert by_session["boat-1"]["profile"] == "codex-boat"
    assert recent._surface(by_session["boat-1"]) == "codex[codex-boat]"
    assert recent._surface(by_session["main-1"]) == "codex"


def test_hub_hit_without_profile_gets_one_from_its_file():
    hit = search._with_profile({"agent": "codex", "profile": None,
                                "file": "/home/u/.codex-boat/sessions/2026/r.jsonl"})
    assert hit["profile"] == "codex-boat"
    windows = search._with_profile({
        "agent": "codex", "profile": None,
        "file": "C:\\Users\\dana\\.codex-boat\\sessions\\2026\\r.jsonl"})
    assert windows["profile"] == "codex-boat"
