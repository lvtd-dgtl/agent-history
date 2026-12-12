"""Every index connection opened by a one-call API is closed before it
returns, not left to the garbage collector.

On Python 3.11+ a sqlite3 connection sits in a reference cycle (its
statement cache), so an unclosed one lives until a GC pass. Windows cannot
delete or replace a file with an open handle, so a leaked index.db handle
breaks a restore in the same process (WinError 32), and in a long-running
`mcp serve` or hub every search would hold one more handle. This test
catches a leak on every OS: it records each connection the code opens and
checks it is closed once the call has returned.
"""
from __future__ import annotations

import sqlite3

import pytest

from agent_history import index, recent, search, show, store
from test_hub_backup import drop, hub, line  # noqa: F401

pytestmark = pytest.mark.skipif(
    not store.extensions_supported(),
    reason="this Python cannot load SQLite extensions, so no index can be opened",
)


@pytest.fixture
def opened(monkeypatch):
    made: list[sqlite3.Connection] = []
    real = sqlite3.connect

    def connect(*args, **kwargs):
        db = real(*args, **kwargs)
        made.append(db)
        return db

    monkeypatch.setattr(sqlite3, "connect", connect)
    return made


def _still_open(made):
    out = []
    for db in made:
        try:
            db.execute("SELECT 1")
        except sqlite3.ProgrammingError:
            continue   # closed
        out.append(db)
    return out


def test_index_search_show_and_recent_close_their_connections(hub, fake_embed,  # noqa: F811
                                                              opened):
    drop(hub, "laptop", "b1.jsonl", line("the batch about the gateway, long enough"))
    assert index.run() == 0
    assert opened and not _still_open(opened), "index.run"
    opened.clear()
    hits = search.search_rows("gateway", mode="text", include_facts=False)
    assert hits and not _still_open(opened), "search_rows"
    opened.clear()
    assert show.rows_for(hits[0]["session_id"]) and not _still_open(opened), "rows_for"
    opened.clear()
    assert recent.recent() and not _still_open(opened), "recent"


def test_a_refused_open_closes_its_connection(hub, fake_embed, opened,  # noqa: F811
                                              monkeypatch):
    drop(hub, "laptop", "b1.jsonl", line("the batch about the gateway, long enough"))
    assert index.run() == 0
    opened.clear()
    monkeypatch.setenv("AGENT_HISTORY_MODEL", "a-different-model")
    with pytest.raises(store.StoreError):
        store.open_for_read()
    assert opened and not _still_open(opened), "open_for_read refused"
