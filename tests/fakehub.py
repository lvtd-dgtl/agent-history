"""A fake SessionHull manager (`shull serve`) for ship tests: loopback only.

It follows CONTRACT.md "M1 Hub" for POST /v1/batches: bearer token, exact
Host, no Origin, Idempotency-Key = sha256 of the body, at most 1 MiB, every
line a JSON object whose machine is the token's; one stored copy per sha.
Behaviour can be switched per test (``mode``) to answer 503, 422, drop the
reply after storing, or return a wrong receipt.
"""
from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX = 1024 * 1024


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
                lines = body.decode("utf-8").splitlines()
                for line in lines:
                    rec = json.loads(line)
                    if not isinstance(rec, dict) or rec.get("machine") != hub.machine:
                        return self._send(422, {"error": "wrong_machine"})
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
            out += [json.loads(line) for line in body.decode("utf-8").splitlines()]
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
                                                                "agent", "project"}:
                        return self._send(400, {"error": "invalid_request"})
                    rows = [r for r in hub.search_rows
                            if all(data.get(f) is None or (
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
