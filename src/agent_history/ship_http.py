"""The http transport for `ship`: POST /v1/batches to a local manager.

The manager (``shull serve`` from SessionHull) listens on 127.0.0.1 and
forwards over its own encrypted tunnel, so this side needs no TLS or Boat
knowledge. Its rules, which this client follows exactly:

- the base URL is ``http://<loopback IP>:<port>``; plain http to anything else
  is refused (``https://`` to any host is allowed, with certificate checks);
- ``Authorization: Bearer <token>``, the token read at send time from a file
  that must be owner-only (0600 or tighter) — never from argv or an
  environment value, never printed;
- an exact ``Host`` header (the URL's ``host:port`` unless configured), no
  ``Origin`` header, no proxy (``http.client`` ignores ``*_proxy``);
- the body is one batch file's bytes, unchanged, with ``Idempotency-Key``
  the sha256 hex of those bytes. A retry sends the same bytes and key, so a
  reply lost after the hub wrote the batch is settled by the next attempt's
  ``duplicate`` receipt.

Only ``request`` touches the network (``post_batch`` here, and the read
routes in ``hub_http``); tests run it against a local fake server.
"""
from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import os
import ssl
import stat
import string
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from . import __version__, config

TIMEOUT = 60
MAX_REPLY = 64 * 1024
_TOKEN_CHARS = set(string.ascii_letters + string.digits + "-._~+/=")


class TransportError(RuntimeError):
    """The destination is misconfigured; nothing was sent. Messages never
    carry the token."""


@dataclass(frozen=True)
class Endpoint:
    scheme: str
    host: str          # what to connect to
    port: int
    host_header: str   # exact Host header value
    path: str          # base path, no trailing slash


@dataclass(frozen=True)
class Reply:
    status: int | None            # None: no HTTP reply (connection error)
    body: dict | None = None      # parsed JSON object, when there was one
    error: str = ""               # short, safe description


def endpoint(url: str, host: str | None = None) -> Endpoint:
    """Parse and check a destination URL. Raises TransportError."""
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme not in ("http", "https"):
        raise TransportError(f"hub URL must be http:// or https://, not {parts.scheme or 'none'}")
    if parts.username or parts.password:
        raise TransportError("hub URL must not carry credentials; use the token file")
    if parts.query or parts.fragment:
        raise TransportError("hub URL must not have a query or fragment")
    hostname = parts.hostname
    if not hostname:
        raise TransportError("hub URL has no host")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError as exc:
        raise TransportError(f"hub URL has a bad port: {exc}") from exc
    if parts.scheme == "http":
        try:
            loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            loopback = False   # a name could resolve anywhere
        if not loopback:
            raise TransportError(
                f"refusing plain http to {hostname}: only a loopback IP "
                "(127.0.0.1 or ::1) may be used without TLS")
    default_host = parts.netloc.rsplit("@", 1)[-1]
    header = (host or default_host).strip()
    if not header or any(c in header for c in "\r\n\t /") or not header.isprintable():
        raise TransportError("hub Host header value is not valid")
    return Endpoint(parts.scheme, hostname, port, header, parts.path.rstrip("/"))


def read_token(path: str) -> str:
    """The bearer token from ``path``: owner-only, one printable line."""
    p = Path(path).expanduser()
    try:
        st = p.stat()
    except OSError as exc:
        raise TransportError(f"cannot read the hub token file {p}: "
                             f"{exc.strerror or 'not found'}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise TransportError(f"hub token file {p} is not a regular file")
    # Owner-only is a POSIX check. Windows has no mode bits or uid (Python
    # reports 0o666 or 0o444 and uid 0 for every file); access there is the
    # ACL's, and a file under the user's profile is private by default.
    if not config.WINDOWS:
        if st.st_mode & 0o077:
            raise TransportError(
                f"hub token file {p} is readable by group or others "
                f"(mode {stat.S_IMODE(st.st_mode):04o}); run: chmod 600 {p}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise TransportError(f"hub token file {p} is not owned by this user")
    try:
        token = p.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        raise TransportError(f"cannot read the hub token file {p}") from exc
    if not token or not set(token) <= _TOKEN_CHARS:
        raise TransportError(f"hub token file {p} must hold one token on one line")
    return token


def body_sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def post_batch(dest: config.Destination, body: bytes,
               timeout: float = TIMEOUT) -> Reply:
    """POST one batch. Raises TransportError for a configuration problem
    (nothing sent); a network failure is a Reply with ``status`` None."""
    ep = endpoint(dest.target, dest.host)
    token = read_token(dest.token_file or "")
    status, raw, error = request(
        ep, token, "/v1/batches", body,
        {"Content-Type": "application/x-ndjson",
         "Idempotency-Key": body_sha256(body)},
        timeout=timeout, max_reply=MAX_REPLY)
    if status is None:
        return Reply(None, error=error)
    parsed = None
    try:
        value = json.loads(raw.decode("utf-8")) if raw else None
        parsed = value if isinstance(value, dict) else None
    except (UnicodeError, ValueError):
        pass
    return Reply(status, parsed, error_code(parsed))


def request(ep: Endpoint, token: str, route: str, body: bytes,
            headers: dict[str, str], *, timeout: float = TIMEOUT,
            max_reply: int = MAX_REPLY) -> tuple[int | None, bytes, str]:
    """POST ``body`` to ``route`` under the endpoint, following the manager's
    rules (exact Host, bearer token, no Origin, no proxy). Returns
    ``(status, raw reply, error)``; ``status`` is None when no HTTP reply
    came back, and ``error`` then names only the exception type. ``route``
    is fixed by the caller: nothing a user typed goes into the URL."""
    if ep.scheme == "https":
        conn = http.client.HTTPSConnection(
            ep.host, ep.port, timeout=timeout, context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(ep.host, ep.port, timeout=timeout)
    try:
        conn.putrequest("POST", f"{ep.path}{route}", skip_host=True,
                        skip_accept_encoding=True)
        conn.putheader("Host", ep.host_header)
        conn.putheader("Authorization", f"Bearer {token}")
        for name, value in headers.items():
            conn.putheader(name, value)
        conn.putheader("Content-Length", str(len(body)))
        conn.putheader("User-Agent", f"agent-history/{__version__}")
        conn.endheaders(body)
        resp = conn.getresponse()
        raw = resp.read(max_reply + 1)
        status = resp.status
    except (OSError, http.client.HTTPException) as exc:
        # Type only: an exception's text is not ours to vouch for.
        return None, b"", type(exc).__name__
    finally:
        conn.close()
    if len(raw) > max_reply:
        return status, b"", "reply_too_large"
    return status, raw, ""


def error_code(body: dict | None) -> str:
    """The hub's error code, kept only in a safe shape for logs."""
    if not body:
        return ""
    for key in ("error", "code"):
        value = body.get(key)
        if isinstance(value, str) and value and len(value) <= 64 and all(
                c.isalnum() or c in "_-." for c in value):
            return value
    return ""
