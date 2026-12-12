"""A fake SessionHull manager (`shull serve`) for ship tests: loopback only.

It follows CONTRACT.md "M1 Hub" for POST /v1/batches: bearer token, exact
Host, no Origin, Idempotency-Key = sha256 of the body, at most 1 MiB, every
line valid under the hub's FORMAT 1 rules (``accepts``, machine included); one
stored copy per sha.
Behaviour can be switched per test (``mode``) to answer 503, 422, drop the
reply after storing, or return a wrong receipt.
"""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX = 1024 * 1024


def accepts(line: str, machine: str) -> bool:
    """A copy of SessionHull's FORMAT 1 record validator (gateway/records.py
    at 111b055), kept here on purpose so the client is checked against the
    hub's rules, not against its own."""

    def distinct(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError()
        return fields

    def invalid(value):
        raise ValueError()

    try:
        line.encode("utf-8").decode("utf-8", "strict")
        row = json.loads(line, object_pairs_hook=distinct, parse_constant=invalid)
        if (
            not isinstance(row, dict)
            or type(row.get("v")) is not int or row["v"] != 1
            or row.get("machine") != machine
            or row.get("role") not in ("user", "assistant", "system", "tool")
            or not all(isinstance(row.get(k), str) for k in
                       ("agent", "session_id", "timestamp", "origin", "cwd", "text"))
            or not row["agent"].strip() or not row["text"].strip()
            or row["agent"] in ("fact", "note", "job", "notes", "jobs", "facts")
            or any("\x1f" in row[k] for k in ("agent", "session_id", "origin"))
            or any(not isinstance(row[k], str) for k in
                   ("agent_id", "agent_type", "fork_of") if k in row)
            or type(row.get("sidechain", False)) is not bool
        ):
            return False
        if "session_uid" in row:
            uid = row["session_uid"]
            if not isinstance(uid, str) or str(uuid.UUID(uid)) != uid:
                return False
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list) or not all(
                isinstance(pair, list) and len(pair) == 2
                and all(isinstance(x, str) for x in pair) for pair in aliases):
            return False
        json.dumps(row, ensure_ascii=False, allow_nan=False).encode()
    except (ValueError, UnicodeError):
        return False
    return True


class FakeHub:
    def __init__(self, token: str, machine: str = "testbox") -> None:
        self.token = token
        self.machine = machine
        self.stored: dict[str, bytes] = {}       # sha -> body
        self.requests: list[dict] = []           # every request seen
        self.mode = "ok"                          # ok|locked|reject|drop_reply|bad_receipt|unauthorized
        self.drop_once = False
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep test output clean
                pass

            def _send(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                req = {"path": self.path, "headers": dict(self.headers.items()),
                       "host_values": self.headers.get_all("Host"),
                       "body": body}
                hub.requests.append(req)
                if self.path != "/v1/batches":
                    return self._send(404, {"error": "not_found"})
                if self.headers.get("Authorization") != f"Bearer {hub.token}" \
                        or hub.mode == "unauthorized":
                    return self._send(401, {"error": "unauthorized"})
                if req["host_values"] != [hub.host_header]:
                    return self._send(421, {"error": "bad_host"})
                if self.headers.get("Origin") is not None:
                    return self._send(403, {"error": "origin_refused"})
                if hub.mode == "locked":
                    return self._send(503, {"error": "vault_locked"})
                if length > MAX:
                    return self._send(413, {"error": "too_big"})
                sha = hashlib.sha256(body).hexdigest()
                if self.headers.get("Idempotency-Key") != sha:
                    return self._send(400, {"error": "bad_idempotency_key"})
                try:
                    lines = body.decode("utf-8").removesuffix("\n").split("\n")
                except UnicodeError:
                    lines = None
                if lines is None or not all(accepts(line, hub.machine) for line in lines):
                    # As the real gateway: one code for every invalid batch.
                    return self._send(422, {"error": "invalid_batch"})
                if hub.mode == "reject":
                    return self._send(422, {"error": "invalid_record"})
                duplicate = sha in hub.stored
                hub.stored.setdefault(sha, body)
                if hub.mode == "drop_reply" or hub.drop_once:
                    hub.drop_once = False
                    # The hub wrote it; the client never sees an answer.
                    self.close_connection = True
                    self.connection.shutdown(2)
                    return
                if hub.mode == "bad_receipt":
                    return self._send(200, {"sha256": "0" * 64, "records": len(lines),
                                            "duplicate": duplicate})
                return self._send(200, {"sha256": sha, "records": len(lines),
                                        "duplicate": duplicate})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.host_header = f"127.0.0.1:{self.port}"
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def records(self) -> list[dict]:
        out = []
        for body in self.stored.values():
            out += [json.loads(line) for line in body.decode("utf-8").removesuffix("\n").split("\n")]
        return out

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class FakeReadHub:
    """A fake `shull serve` for the read routes, CONTRACT.md "M1 Hub":
    POST /v1/search ``{"query","k","machine"?,"agent"?,"project"?}`` and
    POST /v1/show ``{"session_id"}`` or ``{"session_uid"}``, with a read
    token, an exact Host and no Origin. ``mode`` switches it to answer
    locked (503 vault_locked), refused (403 read_required) or stale (rows
    wrapped as ``{"rows", "index_stale"}``)."""

    def __init__(self, token: str) -> None:
        self.token = token
        self.search_rows: list[dict] = []
        self.sessions: dict[str, list[dict]] = {}
        self.requests: list[dict] = []
        self.mode = "ok"
        self.ignore_exclude = False
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                hub.requests.append({"path": self.path, "headers": dict(self.headers.items()),
                                     "host_values": self.headers.get_all("Host"),
                                     "body": body})
                if self.path not in ("/v1/search", "/v1/show"):
                    return self._send(404, {"error": "unknown"})
                if self.headers.get("Origin") is not None:
                    return self._send(403, {"error": "refused"})
                if hub.host_values_ok(self.headers.get_all("Host")) is False:
                    return self._send(403, {"error": "refused"})
                if hub.mode == "locked":
                    return self._send(503, {"error": "vault_locked"})
                if self.headers.get("Authorization") != f"Bearer {hub.token}" \
                        or hub.mode == "refused":
                    return self._send(403, {"error": "read_required"})
                try:
                    data = json.loads(body)
                except ValueError:
                    return self._send(400, {"error": "invalid_request"})
                if self.path == "/v1/show":
                    if set(data) not in ({"session_id"}, {"session_uid"}):
                        return self._send(400, {"error": "invalid_request"})
                    rows = hub.sessions.get(next(iter(data.values())), [])
                else:
                    k = data.get("k", 8)
                    if not isinstance(data.get("query"), str) or type(k) is not int \
                            or not 1 <= k <= 20 or set(data) - {"query", "k", "machine",
                                                                "agent", "project",
                                                                "exclude_machine"}:
                        return self._send(400, {"error": "invalid_request"})
                    skip = data.get("exclude_machine", [])
                    skip = [skip] if isinstance(skip, str) else skip
                    if "exclude_machine" in data and (
                            not isinstance(skip, list) or not 1 <= len(skip) <= 16
                            or not all(isinstance(m, str) for m in skip)):
                        return self._send(400, {"error": "bad_request"})
                    if hub.ignore_exclude:   # a hub older than the field
                        skip = []
                    rows = [r for r in hub.search_rows
                            if r.get("machine") not in skip and
                            all(data.get(f) is None or (
                                data[f] in (r.get("cwd") or "") if f == "project"
                                else r.get(f) == data[f])
                                for f in ("machine", "agent", "project"))][:k]
                if hub.mode == "stale":
                    return self._send(200, {"rows": rows, "index_stale": True})
                return self._send(200, rows)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.host_header = f"127.0.0.1:{self.port}"
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def host_values_ok(self, values) -> bool:
        return values == [self.host_header]

    def bodies(self, path: str) -> list[dict]:
        return [json.loads(r["body"]) for r in self.requests if r["path"] == path]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
