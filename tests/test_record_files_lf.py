"""Every batch and record file is written with ``\\n`` line ends, on every OS.

The hub splits a batch on ``\\n`` only and keys idempotency and sha256 on
the exact bytes, and the 1 MiB cap counts one byte per newline. A text-mode
write on Windows would turn each ``\\n`` into ``\\r\\n``. These checks only
bite on Windows; elsewhere they pin the intent.
"""
from __future__ import annotations

from agent_history import facts, mcp_server, notes, ship


def _lf_only(raw: bytes, lines: int) -> None:
    assert b"\r" not in raw
    assert raw.count(b"\n") == lines and raw.endswith(b"\n")


def test_ship_batch_is_lf_only(tmp_path):
    path = ship._write_batch(tmp_path, "b.jsonl", ['{"a": 1}', '{"b": 2}'])
    _lf_only(path.read_bytes(), 2)


def test_mcp_record_batch_is_lf_only(tmp_path):
    path = mcp_server._write_batch(tmp_path, '{"a": 1}', "rec-1")
    _lf_only(path.read_bytes(), 1)


def test_note_and_fact_files_are_lf_only(tmp_path):
    note = notes.write_file(tmp_path / "n", {"note_id": "n1", "text": "x"})
    fact = facts.write_file(tmp_path / "f", {"fact_id": "f1", "text": "y"})
    _lf_only(note.read_bytes(), 1)
    _lf_only(fact.read_bytes(), 1)
