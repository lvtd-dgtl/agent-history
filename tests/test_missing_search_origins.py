from agent_history import config, search


def _hit(path, machine):
    return {'agent': 'claude-code', 'file': path, 'session_id': 's', 'cwd': '/x',
            'timestamp': '2026-01-01T00:00:00Z', 'role': 'user', 'text': 'hello',
            'machine': machine, 'score': None, 'distance': None}


def test_search_marks_missing_local_file_but_not_remote(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(config, 'machine_id', lambda: 'here')
    existing = tmp_path / 'present.jsonl'
    existing.touch()
    missing = str(tmp_path / 'missing.jsonl')
    search.emit([_hit(str(existing), 'here'), _hit(missing, 'here'),
                 _hit(missing, 'another-machine')], full=False, as_json=False)
    output = capsys.readouterr().out.splitlines()
    lines = [line for line in output if 'file:' in line]
    assert '[gone' not in lines[0]
    assert '[gone' in lines[1]
    assert '[gone' not in lines[2]
