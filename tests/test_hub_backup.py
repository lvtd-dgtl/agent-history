"""Item 10: serial embeddings, vector-format guards, and hub backups that
cover the inbox, processed batches, ship state and identity files, with
re-pairing required after a restore."""
from __future__ import annotations

import json
import sqlite3

import pytest

from agent_history import backup, cli, config, embed, index, mcp_server, search, ship, store
from agent_history.adapters.inbox import InboxAdapter

pytestmark = pytest.mark.skipif(not store.extensions_supported(),
                                reason="this Python cannot load SQLite extensions")


def line(text, **over):
    rec = {"v": 1, "machine": "laptop", "agent": "claude-code",
           "origin": "/home/me/s.jsonl", "session_id": "s1", "cwd": "/work",
           "timestamp": "2026-01-01T00:00:00Z", "role": "user", "text": text}
    rec.update(over)
    return json.dumps(rec)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    monkeypatch.setenv("AGENT_HISTORY_INBOX", str(inbox))
    monkeypatch.setenv("AGENT_HISTORY_TENANTS", str(tmp_path / "tenants"))
    return inbox


def drop(inbox, machine, name, *lines):
    d = inbox / machine
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("\n".join(lines) + "\n")
    return d / name


def recall(text):
    return [r["text"] for r in search.search_rows(text, mode="text", include_facts=False)]


# ------------------------------------------------------------ 10a: embeddings

def test_embeddings_stay_serial_and_in_order(hub, fake_embed, monkeypatch):
    drop(hub, "laptop", "b1.jsonl",
         *[line(f"message number {n} about the deploy, long enough") for n in range(6)])
    active = {"now": 0, "max": 0}
    order = []
    real = embed.embed

    def watched(text, timeout=120):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        order.append(text)
        try:
            return real(text)
        finally:
            active["now"] -= 1

    monkeypatch.setattr(embed, "embed", watched)
    assert index.run() == 0
    assert active["max"] == 1, "one embed call at a time"
    stored = [r[0] for r in store.open_for_read().execute(
        "SELECT text FROM chunks ORDER BY id")]
    assert order == stored, "stored in the order embedded, each before the next"


def test_a_second_embedding_run_in_the_process_is_refused(fake_embed):
    db, _ = store.open_for_write()
    with index._EMBEDDING:  # as if another thread were embedding now
        with pytest.raises(RuntimeError, match="serial"):
            index._embed_pending(db, [], index._Uids(db))
    assert index._embed_pending(db, [], index._Uids(db)) == 0
    db.close()


def test_a_new_store_records_its_vector_format(fake_embed):
    db, _ = store.open_for_write()
    assert store.get_meta(db, "vector_format") == store.VECTOR_FORMAT
    db.close()


def test_a_store_from_before_the_key_is_stamped_not_refused(fake_embed):
    db, _ = store.open_for_write()
    db.execute("DELETE FROM meta WHERE key = 'vector_format'")
    db.commit()
    db.close()
    db, _ = store.open_for_write()
    assert store.get_meta(db, "vector_format") == store.VECTOR_FORMAT
    db.close()


def stamp_foreign_format(path):
    db = sqlite3.connect(path)
    db.execute("UPDATE meta SET value = 'vec0/int8/cosine/v2' WHERE key = 'vector_format'")
    db.commit()
    db.close()


def test_indexing_into_an_incompatible_format_is_refused_before_writing(hub, fake_embed):
    store.open_for_write()[0].close()
    stamp_foreign_format(config.db_path())
    f = drop(hub, "laptop", "b1.jsonl", line("hello from the laptop, long enough"))
    with pytest.raises(store.StoreError, match="vector format"):
        store.open_for_write()
    with pytest.raises(store.StoreError, match="vector format"):
        index.run()
    db = sqlite3.connect(config.db_path())
    assert db.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
    assert f.exists(), "the batch waits; nothing was written"


def test_vectors_of_another_dimension_are_not_mixed_in(fake_embed, monkeypatch):
    db, dim = store.open_for_write()
    assert dim == 8
    monkeypatch.setattr(embed, "embed", lambda text, timeout=120: [0.5] * 4)
    from agent_history.adapters import Record
    rec = Record(agent="a", origin="o", session_id="s", cwd="/", timestamp="t",
                 role="user", text="text long enough to embed")
    with pytest.raises(store.StoreError, match="4-dimensional"):
        index._embed_pending(db, [(rec, rec.text, "h1", ("r", 0, 0, 5))], index._Uids(db))
    assert db.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
    db.close()


# ---------------------------------------------------------- 10b: hub backups

def seed_hub(hub, fake_embed):
    """An indexed batch (now in .processed), a pending one, a note file, ship
    state with a queued batch, an outbox per destination and a token file."""
    drop(hub, "laptop", "b1.jsonl", line("the indexed batch about the gateway, long enough"))
    assert index.run() == 0
    pending = drop(hub, "laptop", "b2.jsonl",
                   line("the pending batch about the zebra migration, long enough"))
    notes = hub / "laptop" / "notes"
    notes.mkdir()
    (notes / "n1.jsonl").write_text("{}\n")
    state = ship.State.open(writable=True)
    state.queue(["d" * 64], "batch-1.jsonl")
    state.db.commit()
    state.db.close()
    for box in ("outbox", "outbox-hub"):
        (config.data_home() / box).mkdir(exist_ok=True)
        (config.data_home() / box / "batch-1.jsonl").write_text("{}\n")
    (config.data_home() / "mcp-tokens.json").write_text('{"tokens": []}\n')
    return pending


def test_the_manifest_covers_inbox_processed_outboxes_and_identity(hub, fake_embed):
    seed_hub(hub, fake_embed)
    made = backup.snapshot("manual", kind="manual")
    manifest = backup.read_manifest(made)
    contents = manifest["contents"]
    for rel in ("inbox/laptop/b2.jsonl", "inbox/.processed/laptop/b1.jsonl",
                "inbox/laptop/notes/n1.jsonl", "outbox/batch-1.jsonl",
                "outbox-hub/batch-1.jsonl", "mcp-tokens.json"):
        assert rel in contents, rel
        assert contents[rel]["bytes"] > 0 and len(contents[rel]["sha256"]) == 64
    assert "ship.db" in manifest["files"], "ship state (receipts) is a store"
    assert manifest["identity"] == ["mcp-tokens.json"]
    assert manifest["inbox"] == str(hub)
    assert backup.verify(made) == []
    (made / "inbox" / "laptop" / "b2.jsonl").write_text("tampered\n")
    (made / "inbox" / ".processed" / "laptop" / "b1.jsonl").unlink()
    problems = backup.verify(made)
    assert any("inbox/laptop/b2.jsonl: changed" in p for p in problems)
    assert any("inbox/.processed/laptop/b1.jsonl: missing" in p for p in problems)
    with pytest.raises(backup.BackupError, match="not intact"):
        backup.restore(made)


def test_restore_with_a_pending_batch_then_recall_finds_it(hub, fake_embed, capsys):
    pending = seed_hub(hub, fake_embed)
    made = backup.snapshot("manual", kind="manual")
    # Disaster: the inbox and the stores are lost.
    import shutil
    shutil.rmtree(hub)
    hub.mkdir()
    for name in ("index.db", "ship.db"):
        config.data_home().joinpath(name).unlink()
    backup.restore(made)
    assert pending.exists(), "the pending batch is back in the inbox"
    assert (hub / ".processed" / "laptop" / "b1.jsonl").exists()
    assert (hub / "laptop" / "notes" / "n1.jsonl").exists()
    state = ship.State.open(writable=False)
    assert state.known("d" * 64), "ship state and its queued receipts survive"
    assert index.run() == 0
    assert recall("zebra migration") == [
        "the pending batch about the zebra migration, long enough"]
    assert recall("gateway")
    assert not InboxAdapter().has_pending()


def test_restore_without_an_inbox_configured_refuses_before_writing(hub, fake_embed,
                                                                    monkeypatch):
    seed_hub(hub, fake_embed)
    made = backup.snapshot("manual", kind="manual")
    monkeypatch.delenv("AGENT_HISTORY_INBOX")
    before = len(backup.backups())
    with pytest.raises(backup.BackupError, match="AGENT_HISTORY_INBOX"):
        backup.restore(made)
    assert len(backup.backups()) == before, "not even the pre-restore copy was made"
    assert backup.pairing_required() is None


def test_restore_of_an_incompatible_vector_format_is_refused(hub, fake_embed):
    seed_hub(hub, fake_embed)
    made = backup.snapshot("manual", kind="manual")
    stamp_foreign_format(made / "index.db")
    # Re-seal the manifest so only the format is wrong, not the checksum.
    manifest = backup.read_manifest(made)
    manifest["files"]["index.db"]["sha256"] = backup._sha256(made / "index.db")
    (made / backup.MANIFEST).write_text(json.dumps(manifest))
    live = config.db_path().read_bytes()
    with pytest.raises(backup.BackupError, match="vector"):
        backup.restore(made)
    assert config.db_path().read_bytes() == live, "nothing was restored"
    assert backup.pairing_required() is None


def test_re_pairing_is_required_after_restore(hub, fake_embed, monkeypatch, capsys):
    seed_hub(hub, fake_embed)
    made = backup.snapshot("manual", kind="manual")
    backup.restore(made)
    info = backup.pairing_required()
    assert info and info["restored_from"] == made.name
    config.secure_file(config.data_home() / "mcp-tokens.json")
    assert mcp_server.serve(transport="http") == 1
    assert "re-issued or checked" in capsys.readouterr().err
    assert cli.main(["backup", "confirm-pairing"]) == 0
    assert backup.pairing_required() is None
    # Past the pairing gate: it now stops at the (empty) token store instead.
    assert mcp_server.serve(transport="http") == 1
    err = capsys.readouterr().err
    assert "re-issued" not in err and "no tokens configured" in err


def test_a_restored_tenant_blocks_the_shared_mcp_server(hub, tmp_path, fake_embed):
    tenant = tmp_path / "tenants" / "kim"
    tenant.mkdir(parents=True)
    (tenant / backup.PAIRING_MARKER).write_text('{"restored_from": "x"}\n')
    assert backup.pairing_blockers() and "kim" in backup.pairing_blockers()[0]


def test_restore_dry_run_mentions_the_inbox_and_re_pairing(hub, fake_embed, capsys):
    seed_hub(hub, fake_embed)
    made = backup.snapshot("manual", kind="manual")
    assert cli.main(["backup", "restore", made.name]) == 0
    out = capsys.readouterr().out
    assert "hub inbox" in out and "confirm-pairing" in out
    assert backup.pairing_required() is None


def _restored_marker():
    (config.data_home() / backup.PAIRING_MARKER).parent.mkdir(parents=True, exist_ok=True)
    (config.data_home() / backup.PAIRING_MARKER).write_text('{"restored_from": "x"}\n')


def test_a_restore_only_warns_local_stdio_serving(hub, monkeypatch, capsys):
    pytest.importorskip("mcp")
    monkeypatch.delenv("AGENT_HISTORY_HUB", raising=False)
    monkeypatch.delenv("AGENT_HISTORY_MCP_TOKEN", raising=False)
    _restored_marker()
    # Past the pairing gate with a warning; it stops at the missing token.
    assert mcp_server.serve(transport="stdio") == 1
    err = capsys.readouterr().err
    assert "warning: restored from a backup" in err
    assert "stdio needs AGENT_HISTORY_MCP_TOKEN" in err


def test_a_restore_blocks_stdio_serving_on_a_hub(hub, monkeypatch, capsys):
    pytest.importorskip("mcp")
    monkeypatch.setenv("AGENT_HISTORY_HUB", "1")
    monkeypatch.delenv("AGENT_HISTORY_MCP_TOKEN", raising=False)
    _restored_marker()
    assert mcp_server.serve(transport="stdio") == 1
    err = capsys.readouterr().err
    assert "error: restored from a backup" in err
    assert "stdio needs" not in err


# ------------------------------------------- review fixes: .processed, restore

def test_an_automatic_backup_lists_processed_without_copying_it(hub, fake_embed):
    seed_hub(hub, fake_embed)
    archive = hub / ".processed" / "laptop"
    (archive / "old-1.jsonl").write_text("x" * 100)
    (archive / "notes").mkdir()
    (archive / "notes" / "n0.jsonl").write_text("{}\n")
    for kind in ("operation", "upgrade"):
        made = backup.snapshot("before something", kind=kind)
        assert not (made / "inbox" / ".processed").exists(), kind
        manifest = backup.read_manifest(made)
        assert not any(rel.startswith("inbox/.processed/") for rel in manifest["contents"])
        assert "inbox/laptop/b2.jsonl" in manifest["contents"], "pending batches still copied"
        listed = manifest["processed"]
        assert sorted(listed["names"]) == ["laptop/b1.jsonl", "laptop/notes/n0.jsonl",
                                           "laptop/old-1.jsonl"]
        assert listed["files"] == 3 and listed["copied"] is False
        assert listed["bytes"] == sum(p.stat().st_size for p in
                                      (hub / ".processed").rglob("*") if p.is_file())
        assert backup.verify(made) == []


def test_an_automatic_backup_does_not_count_processed_against_free_space(
        hub, fake_embed, monkeypatch):
    seed_hub(hub, fake_embed)
    (hub / ".processed" / "laptop" / "big.jsonl").write_bytes(b"x" * (8 * 2**20))
    stores = backup.stores()
    wal = [p.with_name(p.name + "-wal") for p in stores]
    need = (backup._tree_bytes(hub) + sum(p.stat().st_size for p in stores)
            + sum(w.stat().st_size for w in wal if w.exists()))

    class Usage:
        free = need + backup.SPACE_MARGIN - 4 * 2**20  # short only if .processed counts

    monkeypatch.setattr(backup.shutil, "disk_usage", lambda _path: Usage)
    assert backup.snapshot("before reindex", kind="operation")
    with pytest.raises(backup.BackupError, match="free space"):
        backup.snapshot("by hand", kind="manual")


def test_a_manual_backup_still_copies_processed(hub, fake_embed):
    seed_hub(hub, fake_embed)
    made = backup.snapshot("by hand", kind="manual")
    assert (made / "inbox" / ".processed" / "laptop" / "b1.jsonl").is_file()
    manifest = backup.read_manifest(made)
    assert "inbox/.processed/laptop/b1.jsonl" in manifest["contents"]
    assert manifest["processed"]["names"] == ["laptop/b1.jsonl"]
    assert manifest["processed"]["copied"] is True


def test_restore_into_a_different_inbox_is_refused_before_writing(hub, fake_embed,
                                                                 tmp_path, monkeypatch):
    seed_hub(hub, fake_embed)
    made = backup.snapshot("by hand", kind="manual")
    other = tmp_path / "other-inbox"
    other.mkdir()
    monkeypatch.setenv("AGENT_HISTORY_INBOX", str(other))
    live = config.db_path().read_bytes()
    count = len(backup.backups())
    with pytest.raises(backup.BackupError, match="--inbox"):
        backup.restore(made)
    assert cli.main(["backup", "restore", made.name, "--yes"]) != 0
    assert list(other.iterdir()) == [], "nothing written to the configured inbox"
    assert config.db_path().read_bytes() == live, "no store restored"
    assert len(backup.backups()) == count, "not even the pre-restore copy"
    assert backup.pairing_required() is None


def test_restore_with_an_explicit_inbox_goes_there(hub, fake_embed, tmp_path,
                                                   monkeypatch):
    seed_hub(hub, fake_embed)
    made = backup.snapshot("by hand", kind="manual")
    other = tmp_path / "other-inbox"
    other.mkdir()
    monkeypatch.setenv("AGENT_HISTORY_INBOX", str(other))
    assert cli.main(["backup", "restore", made.name, "--yes", "--inbox", str(other)]) == 0
    assert (other / "laptop" / "b2.jsonl").is_file()
    assert (other / ".processed" / "laptop" / "b1.jsonl").is_file()
    assert backup.pairing_required() is not None


def test_batches_indexed_after_the_backup_are_re_queued_by_restore(hub, fake_embed, capsys):
    seed_hub(hub, fake_embed)
    assert index.run() == 0  # b2 indexed and archived too
    made = backup.snapshot("before reindex", kind="operation")
    drop(hub, "laptop", "b3.jsonl", line("batch B about the walrus rollout, long enough"))
    assert index.run() == 0
    assert (hub / ".processed" / "laptop" / "b3.jsonl").exists()
    assert recall("walrus rollout")
    capsys.readouterr()
    backup.restore(made)
    assert "re-queued 1 batch" in capsys.readouterr().err
    assert (hub / "laptop" / "b3.jsonl").exists(), "back in the pending inbox"
    assert (hub / ".processed" / "laptop" / "b1.jsonl").exists(), "known batches stay"
    assert index.run() == 0
    assert recall("walrus rollout") == ["batch B about the walrus rollout, long enough"]
    assert recall("gateway")
    assert not InboxAdapter().has_pending()


@pytest.mark.skipif(not hasattr(__import__("os"), "geteuid"), reason="POSIX ownership")
def test_restore_as_root_gives_created_inbox_dirs_the_inbox_owner(hub, fake_embed,
                                                                  monkeypatch):
    import os
    import shutil

    seed_hub(hub, fake_embed)
    made = backup.snapshot("by hand", kind="manual")
    shutil.rmtree(hub / "laptop")  # the machine directory is gone
    hub.chmod(0o750)
    owned = {}  # inode -> (uid, gid)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "fchown", lambda fd, uid, gid:
                        owned.__setitem__(os.fstat(fd).st_ino, (uid, gid)))
    backup.restore(made)
    st = hub.stat()
    machine = hub / "laptop"
    assert owned[machine.stat().st_ino] == (st.st_uid, st.st_gid)
    assert machine.stat().st_mode & 0o7777 == 0o750
    assert owned[(machine / "b2.jsonl").stat().st_ino] == (st.st_uid, st.st_gid)
    assert hub.stat().st_ino not in owned, "the existing inbox root is left alone"


@pytest.mark.skipif(not hasattr(__import__("os"), "geteuid"), reason="POSIX symlinks")
def test_restore_never_writes_through_a_link_planted_in_the_inbox(hub, fake_embed,
                                                                  tmp_path, monkeypatch):
    import os
    import shutil

    seed_hub(hub, fake_embed)
    made = backup.snapshot("by hand", kind="manual")
    outside = tmp_path / "outside"
    outside.mkdir()
    (hub / "laptop" / "b2.jsonl").unlink()
    (hub / "laptop" / "b2.jsonl").symlink_to(outside / "written-by-root")
    shutil.rmtree(hub / ".processed")
    (hub / ".processed").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "fchown", lambda *a: None)
    backup.restore(made)
    assert list(outside.iterdir()) == [], "nothing written through either link"


# --------------------------- restore as root into an inbox others can write to
#
# The shipper (another user) can write into the inbox while a root restore
# runs, so any path below it may be a symlink, planted beforehand or swapped
# in between a check and a use.

posix_only = pytest.mark.skipif(__import__("sys").platform == "win32",
                                reason="POSIX symlinks and ownership")


def as_root(monkeypatch):
    import os

    owned = {}
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "fchown", lambda fd, uid, gid:
                        owned.__setitem__(os.fstat(fd).st_ino, (uid, gid)))
    return owned


def indexed_after(hub, made_kind="operation"):
    """A backup, then batch b3 arriving and being indexed (now in .processed)."""
    made = backup.snapshot("before reindex", kind=made_kind)
    drop(hub, "laptop", "b3.jsonl", line("batch B about the walrus rollout, long enough"))
    assert index.run() == 0
    assert (hub / ".processed" / "laptop" / "b3.jsonl").exists()
    return made


@posix_only
def test_a_symlinked_machine_dir_is_not_followed_by_the_re_queue(hub, fake_embed, tmp_path,
                                                                 monkeypatch, capsys):
    import shutil

    seed_hub(hub, fake_embed)
    made = indexed_after(hub)
    outside = tmp_path / "outside"
    outside.mkdir()
    shutil.rmtree(hub / "laptop")
    (hub / "laptop").symlink_to(outside, target_is_directory=True)
    as_root(monkeypatch)
    capsys.readouterr()
    backup.restore(made)
    err = capsys.readouterr().err
    assert list(outside.iterdir()) == [], "nothing moved or written through the link"
    assert (hub / ".processed" / "laptop" / "b3.jsonl").exists(), "left where it was"
    assert "laptop" in err and "symbolic link" in err
    assert backup.pairing_required() is not None, "the restore of the stores counts"


@posix_only
def test_a_dangling_symlinked_machine_dir_does_not_fail_the_restore(hub, fake_embed, tmp_path,
                                                                    monkeypatch, capsys):
    import shutil

    seed_hub(hub, fake_embed)
    made = indexed_after(hub)
    shutil.rmtree(hub / "laptop")
    (hub / "laptop").symlink_to(tmp_path / "nowhere", target_is_directory=True)
    as_root(monkeypatch)
    capsys.readouterr()
    backup.restore(made)  # no BackupError after the stores are written
    err = capsys.readouterr().err
    assert not (tmp_path / "nowhere").exists(), "the link is never followed to create it"
    assert (hub / "laptop").is_symlink()
    assert "symbolic link" in err
    assert backup.pairing_required() is not None
    assert not recall("walrus rollout"), "the stores are the backup's"


@posix_only
def test_a_parent_dir_swapped_for_a_link_mid_restore_is_not_written_through(
        hub, fake_embed, tmp_path, monkeypatch):
    import os

    seed_hub(hub, fake_embed)
    made = backup.snapshot("by hand", kind="manual")
    (hub / "laptop" / "b2.jsonl").unlink()  # restore will put it back
    outside = tmp_path / "outside"
    outside.mkdir()
    real_open = os.open
    swapped = []

    def racing_open(path, flags, *args, **kwargs):
        # Just before the restored batch is created, the shipper swaps its
        # parent directory for a link to somewhere else.
        if flags & os.O_CREAT and str(path).endswith("b2.jsonl") and not swapped:
            os.rename(hub / "laptop", hub / "laptop-moved")
            (hub / "laptop").symlink_to(outside, target_is_directory=True)
            swapped.append(True)
        return real_open(path, flags, *args, **kwargs)

    as_root(monkeypatch)
    monkeypatch.setattr(os, "open", racing_open)
    backup.restore(made)
    assert swapped, "the race was exercised"
    assert list(outside.iterdir()) == [], "nothing created through the swapped parent"


@posix_only
def test_a_final_target_swapped_for_a_link_is_not_written_or_chmodded_through(
        hub, fake_embed, tmp_path, monkeypatch):
    import os

    seed_hub(hub, fake_embed)
    made = backup.snapshot("by hand", kind="manual")
    (hub / "laptop" / "b2.jsonl").unlink()
    victim = tmp_path / "victim"
    victim.write_text("not root's to change\n")
    victim.chmod(0o644)
    real_open = os.open
    swapped = []

    def racing_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        # Right after restore creates the batch, the shipper replaces the
        # new name with a link to a file of someone else's.
        if flags & os.O_CREAT and str(path).endswith("b2.jsonl") and not swapped:
            os.unlink(hub / "laptop" / "b2.jsonl")
            (hub / "laptop" / "b2.jsonl").symlink_to(victim)
            swapped.append(True)
        return fd

    as_root(monkeypatch)
    monkeypatch.setattr(os, "open", racing_open)
    backup.restore(made)
    assert swapped, "the race was exercised"
    assert victim.read_text() == "not root's to change\n"
    assert victim.stat().st_mode & 0o777 == 0o644, "not chmodded through the link"


def test_a_batch_pending_at_backup_time_is_not_queued_twice(hub, fake_embed, capsys):
    seed_hub(hub, fake_embed)
    made = backup.snapshot("before reindex", kind="operation")  # b2 pending in it
    assert index.run() == 0  # b2 indexed after the backup
    assert (hub / ".processed" / "laptop" / "b2.jsonl").exists()
    capsys.readouterr()
    backup.restore(made)
    assert (hub / "laptop" / "b2.jsonl").exists(), "put back as the backup had it"
    assert sorted(p.name for p in (hub / "laptop").glob("*.jsonl")) == ["b2.jsonl"], \
        "and not re-queued from .processed as well"
    assert (hub / ".processed" / "laptop" / "b2.jsonl").exists()
    assert "re-queued 0 batch" in capsys.readouterr().err
    assert index.run() == 0
    assert recall("zebra migration") == [
        "the pending batch about the zebra migration, long enough"]


def test_notes_and_facts_indexed_after_the_backup_are_re_queued(hub, fake_embed, capsys):
    from agent_history import facts, notes

    def source():
        return notes.make_source(session_id="sess-1", machine="laptop")

    seed_hub(hub, fake_embed)
    (hub / "laptop" / "notes" / "n1.jsonl").unlink()  # not a real note
    notes.write_file(hub / "laptop" / "notes",
                     notes.build(title="Before", summary="kept by the backup", source=source()))
    facts.write_file(hub / "laptop" / "facts", facts.build("gateway", "owner", "kim"))
    assert notes.index_inbox() == 0 and facts.index_inbox() == 0
    made = backup.snapshot("before forget", kind="operation")
    later_note = notes.write_file(
        hub / "laptop" / "notes",
        notes.build(title="After", summary="the walrus note", source=source()))
    later_fact = facts.write_file(hub / "laptop" / "facts", facts.build("walrus", "owner", "lee"))
    assert notes.index_inbox() == 0 and facts.index_inbox() == 0
    capsys.readouterr()
    backup.restore(made)
    err = capsys.readouterr().err
    assert "2 note/fact file(s) indexed after" in err
    assert later_note.exists() and later_fact.exists(), "back where the hub reads them"
    assert sorted(p.name for p in (hub / "laptop" / "notes").iterdir()) == [later_note.name]
    assert sorted(p.name for p in (hub / "laptop" / "facts").iterdir()) == [later_fact.name]
    assert not facts.rows("walrus"), "the restored store predates it"
    assert notes.index_inbox() == 0 and facts.index_inbox() == 0
    assert [r["value"] for r in facts.rows("walrus")] == ["lee"]
    assert len(facts.rows("gateway")) == 1, "no duplicate"
    assert {n["title"] for n in notes.search("note", mode="text")} >= {"After"}
    db, _ = notes.open_store(write=False)
    try:
        assert db.execute("SELECT count(*) FROM notes").fetchone()[0] == 2
    finally:
        db.close()


@posix_only
def test_a_pending_batch_restore_cannot_put_back_is_still_accounted_for(
        hub, fake_embed, tmp_path, monkeypatch, capsys):
    import shutil

    seed_hub(hub, fake_embed)            # b2 is pending at backup time
    made = backup.snapshot("before reindex", kind="operation")
    assert index.run() == 0              # b2 indexed since: now archived
    assert (hub / ".processed" / "laptop" / "b2.jsonl").exists()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    shutil.rmtree(hub / "laptop")
    (hub / "laptop").symlink_to(outside, target_is_directory=True)
    as_root(monkeypatch)
    capsys.readouterr()
    backup.restore(made)
    err = capsys.readouterr().err
    assert list(outside.iterdir()) == []
    assert (hub / ".processed" / "laptop" / "b2.jsonl").exists()
    left = [l for l in err.splitlines() if "left" in l and ".processed" in l]
    assert left and "laptop" in left[0], err


@posix_only
def test_a_pending_batch_whose_copy_fails_is_re_queued_from_the_archive(
        hub, fake_embed, monkeypatch, capsys):
    from agent_history import backup as backup_module

    seed_hub(hub, fake_embed)
    made = backup.snapshot("before reindex", kind="operation")
    assert index.run() == 0
    real = backup_module._Inbox._create

    def refuse_b2(self, parent, name):
        if name == "b2.jsonl":
            raise PermissionError(13, "Permission denied")
        return real(self, parent, name)

    monkeypatch.setattr(backup_module._Inbox, "_create", refuse_b2)
    backup.restore(made)
    assert (hub / "laptop" / "b2.jsonl").exists(), "re-queued from .processed"
    assert not (hub / ".processed" / "laptop" / "b2.jsonl").exists()
