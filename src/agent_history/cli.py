"""Command line interface."""
from __future__ import annotations

import argparse
import datetime
import json
import sys

from . import (__version__, adapters, config, coverage, embed, index, inject,
               recent, remote, scrub, search, ship, show, store, sync, timeaxis, trigger,
               viewer)

COMMANDS = {"index", "reindex", "reembed", "search", "sources", "doctor",
            "datadir", "trigger", "show", "sessions", "serve", "inject", "docs",
            "purge", "strict", "scrub", "relabel", "ship", "ship-jobs", "confirm-indexed",
            "boat-export",
            "serve-ssh", "mcp", "import", "notes", "sync", "notify", "fact", "eval",
            "backup"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-history",
        description="Local semantic search over AI coding agent transcripts.",
    )
    parser.add_argument(
        "--version", action="version", version=f"agent-history {__version__}"
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("index", help="incrementally update the index")
    re_ix = sub.add_parser(
        "reindex", help="wipe and rebuild from what is on disk (destructive)")
    re_ix.add_argument("--force", action="store_true",
                       help="discard chunks whose source files are gone")
    sub.add_parser(
        "reembed",
        help="re-embed every stored chunk with the configured model — "
             "keeps all history, unlike reindex")
    pur = sub.add_parser(
        "purge", help="permanently delete indexed chunks (surgical or total)")
    pur.add_argument("--cwd", help="delete chunks whose directory matches")
    pur.add_argument("--session", help="delete chunks of one session id")
    pur.add_argument("--agent", help="delete chunks from one agent")
    pur.add_argument("--all", action="store_true", dest="everything",
                     help="delete the entire index (total destruction)")
    pur.add_argument("--tenant", help="hub: purge this tenant's index (one "
                                      "file per tenant under the tenants root)")
    pur.add_argument("--yes", action="store_true",
                     help="actually delete; without it, only previews the count")

    scr = sub.add_parser(
        "scrub", help="redact secrets already stored in the index")
    scr.add_argument("--yes", action="store_true",
                     help="rewrite the affected chunks; without it, only previews")

    rel = sub.add_parser(
        "relabel", help="label existing subagent chunks in the local index "
                        "(preview unless --apply)")
    rel.add_argument("--apply", action="store_true",
                     help="write the labels; without it, only previews")

    imp = sub.add_parser(
        "import",
        help="backfill from a data export (claude.ai), deduplicated on re-import")
    imp.add_argument("kind", choices=["claude-ai"],
                     help="export format")
    imp.add_argument("path", help="the unpacked export directory")
    imp.add_argument("--dry-run", action="store_true", dest="dry_run",
                     help="parse and count only — no index, no Ollama")

    strict = sub.add_parser(
        "strict", help="compliance profile: injection off + scoped to project")
    strict.add_argument("action", nargs="?", default="status",
                        choices=["on", "off", "status"])

    sub.add_parser("sources", help="print the directories that will be scanned")
    sub.add_parser("datadir", help="print the data directory (index, log, lock)")
    doc_cmd = sub.add_parser("doctor", help="diagnose the installation")
    doc_cmd.add_argument(
        "--coverage", action="store_true",
        help="compare what is on disk with what is indexed, per source, and "
             "flag empty or truncated transcripts (read-only)")
    doc_cmd.add_argument("--lag-hours", type=float,
                         default=coverage.LAG_WARN_HOURS, dest="lag_hours",
                         help="with --coverage: warn when a source is this "
                              f"far ahead of the index (default "
                              f"{coverage.LAG_WARN_HOURS:g})")
    doc_cmd.add_argument("--json", action="store_true", dest="as_json",
                         help="with --coverage: machine-readable output")

    trig = sub.add_parser(
        "trigger", help="index in the background (used by editor hooks)")
    trig.add_argument("label", nargs="?", default="manual",
                      help="what triggered this, recorded in the log")
    trig.add_argument("--if-changed", action="store_true", dest="if_changed",
                      help="do nothing unless a transcript changed")
    trig.add_argument("--foreground", action="store_true",
                      help="wait for indexing instead of detaching")

    syn = sub.add_parser(
        "sync", help="index + ship only the transcripts that changed "
                     "(started by `agent-history-notify`; cron: --sweep --once)")
    syn.add_argument("--sweep", action="store_true",
                     help="also stat every transcript and process changed ones")
    syn.add_argument("--once", action="store_true",
                     help="one pass, no debounce wait or lingering")
    sub.add_parser("notify", help="hook entry point: spool the transcript "
                                  "named on stdin and start `sync`")

    shp = sub.add_parser(
        "ship", help="send redacted records to the hub "
                     "(AGENT_HISTORY_HUB_INGEST)")
    shp.add_argument("--dry-run", action="store_true", dest="dry_run",
                     help="report what would be sent; write and upload nothing")
    shp.add_argument("--migrate-keys", action="store_true", dest="migrate",
                     help="only alias already-shipped records under "
                          "path-independent keys (run before moving transcripts)")
    shp.add_argument("--backfill-from-index", action="store_true",
                     dest="backfill",
                     help="also send chunks already in the local index "
                          "(covers transcripts no longer on disk)")
    shp.add_argument("--policy", metavar="FILE", default=None,
                     help="JSON allow-list of agents and projects that may ship "
                          "to the http destinations (and to ssh only with --to "
                          "ssh); else AGENT_HISTORY_SHIP_POLICY_<NAME> or "
                          "AGENT_HISTORY_SHIP_POLICY. An http destination ships "
                          "nothing without one")
    shp.add_argument("--to", metavar="NAME", default=None, dest="only",
                     help="only this destination (ssh, hub, or a named one)")
    shp.add_argument("--status", action="store_true",
                     help="show each destination's waiting, held and received "
                          "batches; send nothing")

    sjb = sub.add_parser(
        "ship-jobs", help="send claude -p job transcripts to the hub "
                          "(AGENT_HISTORY_JOBS_DIR, AGENT_HISTORY_HUB_INGEST)")
    sjb.add_argument("--final", metavar="JOB_ID",
                     help="ship one job and exit 0 only once the hub has "
                          "confirmed every record of it (the runner's last step)")
    sjb.add_argument("--wait", type=int, default=300, metavar="SECONDS",
                     help="with --final: how long to wait for another ship "
                          "to finish (default 300)")
    sjb.add_argument("--dry-run", action="store_true", dest="dry_run",
                     help="report what would be sent; write and upload nothing")

    cix = sub.add_parser(
        "confirm-indexed",
        help="has the hub indexed a claude -p job? 0 yes, 1 not yet or partial, "
             "2 config or credential error (run on OpsBot's side, never as claude-jobs)")
    cix.add_argument("--job", required=True, metavar="JOB_ID")
    cix.add_argument("--json", action="store_true", dest="as_json")
    cix.add_argument("--receipt", metavar="FILE",
                     help="also write the result JSON to FILE (atomically)")
    cix.add_argument("--tenant", help="hub tenant to read (a key that reads several)")
    cix.add_argument("--local", action="store_true",
                     help="read this machine's index instead (on the hub itself)")

    bxp = sub.add_parser(
        "boat-export", help="pull Boat VMs' Claude Code transcripts into a job and "
                            "ship them; 0 safe to delete (arrived and indexed), "
                            "4 arrived, awaiting index confirmation")
    bxp.add_argument("--job", required=True, metavar="JOB_ID",
                     help="the claude -p job the VMs belong to")
    bxp.add_argument("vms", nargs="+", metavar="VM_ID", help="Boat sandbox ids")
    bxp.add_argument("--check", action="store_true",
                     help="re-confirm earlier exports from their receipts "
                          "without calling Boat")
    bxp.add_argument("--allow-empty", action="store_true", dest="allow_empty",
                     help="accept a VM with no transcripts")
    bxp.add_argument("--wait", type=int, default=300, metavar="SECONDS",
                     help="how long the final ship waits for the ship lock")
    bxp.add_argument("--boat-timeout", type=int, default=180, metavar="SECONDS",
                     help="timeout for each Boat API call (default 180)")
    bxp.add_argument("--index-receipt", metavar="FILE", dest="index_receipt",
                     help="the runner's confirm-indexed result (default: "
                          "<jobs>/<job_id>/index-confirmed.json)")

    nts = sub.add_parser("notes", help="session notes: summaries kept apart "
                                        "from transcripts, each linked to its source")
    nts_sub = nts.add_subparsers(dest="notes_action", required=True)
    nadd = nts_sub.add_parser("add", help="write one note (append-only)")
    nadd.add_argument("--title", required=True)
    nadd.add_argument("--summary", required=True)
    nadd.add_argument("--decision", action="append", dest="decisions", default=[])
    nadd.add_argument("--finding", action="append", dest="findings", default=[])
    nadd.add_argument("--link", action="append", dest="links", default=[])
    nadd.add_argument("--chat-url", dest="chat_url",
                      help="source: a https://claude.ai/chat/<uuid> conversation")
    nadd.add_argument("--duet-channel", dest="duet_channel",
                      help="source: a Duet channel id (with --duet-message)")
    nadd.add_argument("--duet-message", dest="duet_message",
                      help="the Duet message id that starts the span")
    nadd.add_argument("--session", dest="session_id",
                      help="source: a Claude Code session id")
    nadd.add_argument("--job", dest="job_id", help="with --session: the claude -p job id")
    nadd.add_argument("--session-machine", dest="session_machine",
                      help="with --session: the machine it ran on (default: this one)")
    nadd.add_argument("--span-start", dest="span_start")
    nadd.add_argument("--span-end", dest="span_end")
    nadd.add_argument("--corrects", help="the note id this one corrects")
    nsearch = nts_sub.add_parser("search", help="search notes only")
    nsearch.add_argument("query", nargs="+")
    nsearch.add_argument("-k", type=int, default=8)
    nsearch.add_argument("--mode", choices=["hybrid", "text", "vector"], default="hybrid")
    nsearch.add_argument("--json", action="store_true", dest="as_json")
    nsweep = nts_sub.add_parser("sweep", help="note sessions that ended or went idle")
    nsweep.add_argument("--idle-minutes", type=float, default=5.0, dest="idle_minutes")
    nsweep.add_argument("--summarizer",
                        help="default: claude (a claude -p call with a small model, "
                             "the machine's Claude login, never ANTHROPIC_API_KEY); "
                             "or a command reading a JSON span on stdin and printing "
                             "{title, summary, ...}. A failed summary falls back to "
                             "first prompt + last message, marked fallback")
    nsweep.add_argument("--session", help="note this session now (session end)")
    nsweep.add_argument("--dry-run", action="store_true", dest="dry_run")
    nts_sub.add_parser("ship", help="upload queued notes to the hub")
    nscrub = nts_sub.add_parser(
        "scrub", help="admin only: replace a leaked secret in one note (and its "
                      "search index), with an audit record that never holds the secret")
    nscrub.add_argument("note_id")
    nscrub.add_argument("--pattern", required=True,
                        help="the leaked text; '-' reads it from stdin (keeps it "
                             "out of ps and shell history)")
    nscrub.add_argument("--reason", required=True, help="why, for the audit trail")
    nts_sub.add_parser("audit", help="list the notes audit trail (scrubs)")
    nmig = nts_sub.add_parser(
        "migrate-records", help="hub: move history_record entries out of the transcript "
                                "index into notes (dry run unless --yes)")
    nmig.add_argument("--yes", action="store_true", help="really move them")
    nts_sub.add_parser("index", help="hub: index notes waiting in the inbox")
    nts_sub.add_parser("hook", help="Claude Code SessionEnd hook: sweep that "
                                    "session in the background")

    ssh = sub.add_parser(
        "serve-ssh",
        help="for authorized_keys command=: run only search/show from "
             "$SSH_ORIGINAL_COMMAND")
    ssh.add_argument("--tenants", metavar="A[,B...]",
                     help="tenant indexes this key may read (hub only); "
                          "taken from the forced command, never from the client")

    find = sub.add_parser("search", help="search the index")
    find.add_argument("query", nargs="+")
    find.add_argument("-k", type=int, default=8, help="results to return (default 8)")
    find.add_argument("--cwd", help="filter by substring of the session's directory")
    find.add_argument("--agent", help="filter by agent, e.g. claude-code, or a "
                                      "comma-separated list: claude-code,codex")
    find.add_argument("--mode", choices=search.MODES, default="hybrid",
                      help="hybrid (default), vector, or text (no Ollama needed)")
    find.add_argument("--sort", choices=search.SORTS, default="relevance",
                      help="relevance (default; near-ties favour newer) or newest")
    find.add_argument("--machine", help="only chunks from this machine")
    find.add_argument("--exclude-machine", action="append", metavar="MACHINE",
                      help="leave out chunks from this machine (repeatable)")
    find.add_argument("--tenant", help="hub tenant to search (default: all "
                                       "this key may read)")
    _add_time(find)
    find.add_argument("--recency", metavar="HALF-LIFE", type=_half_life,
                      help="lean toward recent chunks: relevance x 0.5^(age / "
                           "HALF-LIFE), e.g. 30d (default: off)")
    _add_filters(find)
    _add_where(find)
    find.add_argument("--full", action="store_true", help="print full chunk text")
    find.add_argument("--json", action="store_true", dest="as_json")

    ctx = sub.add_parser(
        "show", help="print the conversation a search hit belongs to")
    ctx.add_argument("target",
                     help="an origin path or session id, as printed by search")
    ctx.add_argument("--around", metavar="TIMESTAMP",
                     help="centre the window on this timestamp instead of the end")
    ctx.add_argument("--limit", type=int, default=40,
                     help="chunks to print (default 40)")
    ctx.add_argument("--tenant", help="hub tenant the conversation is in")
    _add_where(ctx)
    ctx.add_argument("--json", action="store_true", dest="as_json")

    sess = sub.add_parser(
        "sessions", help="list the most recently active sessions")
    sess.add_argument("-n", "--limit", type=int, default=20,
                        help="sessions to list (default 20)")
    sess.add_argument("--agent", help="only one agent, e.g. claude-code")
    sess.add_argument("--cwd", help="filter by substring of the session's directory")
    sess.add_argument("--all", action="store_true", dest="include_pseudo",
                        help="also list memory files, docs and subagent "
                             "transcripts (hidden by default)")
    sess.add_argument("--json", action="store_true", dest="as_json")

    serve = sub.add_parser(
        "serve", help="local web viewer on 127.0.0.1 (loopback only)")
    serve.add_argument("--port", type=_port, default=viewer.DEFAULT_PORT,
                       help="1-65535, or 0 for an OS-assigned port")

    inj = sub.add_parser(
        "inject",
        help="auto-inject relevant past context into new prompts (on by default)")
    inj.add_argument("action", nargs="?", default="status",
                     choices=["on", "off", "toggle", "status", "run"],
                     help="'run' is the hook entry point and reads stdin")

    doc = sub.add_parser(
        "docs", help="manage documentation roots to index (persisted)")
    doc.add_argument("action", nargs="?", default="list",
                     choices=["add", "remove", "list"])
    doc.add_argument("path", nargs="?", help="directory, for add/remove")

    fct = sub.add_parser(
        "fact", help="curated facts with valid time: the current value of a "
                     "thing, and what it replaced")
    fct_sub = fct.add_subparsers(dest="fact_command", required=True)
    fset = fct_sub.add_parser("set", help="record a value (the old one stays "
                                          "as history)")
    fret = fct_sub.add_parser("retire", help="record that a value stopped "
                                             "being true")
    for target in (fset, fret):
        target.add_argument("subject", help='what it is about, e.g. "lvtd-fleet-1"')
        target.add_argument("predicate", help='which property, e.g. "ssh"')
        if target is fset:
            target.add_argument("value")
            target.add_argument("--scope", metavar="DIR",
                                help="only true inside this directory tree "
                                     "(default: everywhere)")
        target.add_argument("--since", metavar="WHEN", type=_when,
                            help="when it became true (default: now)")
        target.add_argument("--source", help="where it came from: a session id, "
                                             "URL, ticket")
    fget = fct_sub.add_parser("get", help="the value in force now (or --as-of)")
    fget.add_argument("subject")
    fget.add_argument("predicate", nargs="?")
    flist = fct_sub.add_parser("list", help="every fact in force")
    for target in (fget, flist):
        target.add_argument("--as-of", dest="as_of", metavar="WHEN", type=_when,
                            help="as things stood then")
        target.add_argument("--history", action="store_true",
                            help="every value, oldest first; * marks the one in force")
        target.add_argument("--json", action="store_true", dest="as_json")
        target.add_argument("--tenant", help="hub tenant to read (default: all "
                                             "this key may read)")
        _add_where(target)
    fforget = fct_sub.add_parser("forget", help="permanently delete a subject's "
                                                "rows on this machine")
    fforget.add_argument("subject")
    fforget.add_argument("predicate", nargs="?")
    fforget.add_argument("--yes", action="store_true",
                         help="actually delete; without it, only previews the count")
    fct_sub.add_parser("ship", help="upload queued facts to the hub")
    fct_sub.add_parser("index", help="hub: store facts waiting in the inbox")

    bak = sub.add_parser(
        "backup", help="back up every store; check the live data against a backup",
        description="Backups are made automatically before a new version first "
                    "writes and before any command that deletes or rewrites rows. "
                    "With no action, makes one now.")
    bak_sub = bak.add_subparsers(dest="backup_action")
    for name, text in (("create", "make a backup now (never pruned automatically)"),
                       ("list", "list this data home's backups"),
                       ("check", "check the live stores and compare with a backup"),
                       ("verify", "check that a backup's files are intact"),
                       ("restore", "put a backup's stores back in place"),
                       ("confirm-pairing", "after a restore: tokens and machine "
                                           "pairings were re-issued or checked, so "
                                           "`mcp serve` may start"),
                       ("delete", "delete one backup")):
        action = bak_sub.add_parser(name, help=text)
        target = action.add_mutually_exclusive_group()
        target.add_argument("--tenant", help="one hub tenant's data home")
        if name in ("create", "list", "check"):
            target.add_argument("--all-tenants", action="store_true",
                                help="every tenant under $AGENT_HISTORY_TENANTS")
        if name == "create":
            action.add_argument("--label", help="a short name for this backup")
        if name in ("verify", "restore", "delete"):
            action.add_argument("name", nargs="?" if name == "verify" else None,
                                default="latest", help="backup directory name, path "
                                                       "or 'latest'")
        if name in ("restore", "delete"):
            action.add_argument("--yes", action="store_true",
                                help="do it; without it, only says what would happen")
        if name == "restore":
            action.add_argument("--inbox", help="put the backup's hub inbox files here "
                                                "(needed when it differs from the inbox "
                                                "the backup was made from)")
        if name == "check":
            action.add_argument("--against", default="latest",
                                help="backup to compare with (default: latest; "
                                     "'none' for no comparison)")
            action.add_argument("--quick", action="store_true",
                                help="PRAGMA quick_check, no full-text check")
            action.add_argument("--no-loss", action="store_true",
                                help="fail when any table has fewer rows than "
                                     "the backup")
        if name in ("list", "check"):
            action.add_argument("--json", dest="as_json", action="store_true")

    evl = sub.add_parser(
        "eval", help="measure retrieval: hit@1, recall@k and MRR over a file "
                     "of queries with known answers")
    evl.add_argument("queries", help="JSONL: one {\"query\": ..., \"expect\": ...} "
                                     "per line (see README)")
    evl.add_argument("-k", type=int, default=10, help="depth to score (default 10)")
    evl.add_argument("--mode", choices=(*search.MODES, "all"), default="hybrid",
                     help="mode to score, or all three side by side")
    evl.add_argument("--recency", metavar="HALF-LIFE", type=_half_life,
                     help="score with this recency half-life too")
    evl.add_argument("--json", action="store_true", dest="as_json")
    evl.add_argument("--details", action="store_true",
                     help="print each query's rank as well")
    _add_filters(evl)

    mcp = sub.add_parser(
        "mcp", help="MCP server for history_recall / history_show / "
                    "history_record (needs the [mcp] extra)")
    mcp_sub = mcp.add_subparsers(dest="mcp_command")
    mserve = mcp_sub.add_parser(
        "serve", help="run the server (default: Streamable HTTP on 127.0.0.1)")
    # `mcp --port 1` and `mcp serve --port 1` both work; the subcommand's
    # copies default to SUPPRESS so they never overwrite the parent's values.
    for target, fallback in ((mcp, None), (mserve, argparse.SUPPRESS)):
        def default(value, fallback=fallback):
            return value if fallback is None else fallback
        target.add_argument("--stdio", action="store_true", default=default(False),
                            help="speak stdio instead of HTTP; the token comes "
                                 "from AGENT_HISTORY_MCP_TOKEN")
        target.add_argument("--host", default=default("127.0.0.1"),
                            help="bind address (default 127.0.0.1)")
        target.add_argument("--port", type=_port, default=default(8765),
                            help="port (default 8765)")
        target.add_argument("--allow-non-loopback", action="store_true",
                            default=default(False),
                            help="permit a non-loopback --host (only behind an "
                                 "authenticating TLS proxy)")
        target.add_argument("--expected-host", default=default(None),
                            metavar="HOST[:PORT]",
                            help="accept only this Host (the proxy's public "
                                 "name), refuse any Origin, and hand the SDK "
                                 "a loopback Host (default: "
                                 "AGENT_HISTORY_MCP_EXPECTED_HOST, else off)")
    mtok = mcp_sub.add_parser("token", help="manage bearer tokens (hashes only "
                                            "are stored, in a 0600 file)")
    mtok_sub = mtok.add_subparsers(dest="token_command", required=True)
    tadd = mtok_sub.add_parser("add", help="create a token and print it once")
    tadd.add_argument("name")
    tadd.add_argument("--scope", required=True, action="append",
                      choices=["read", "write", "ingest"],
                      help="read (recall/show/fact_get), write (record/note/"
                           "fact) or ingest (batch upload only: no MCP access); "
                           "repeatable, but prefer one scope per token")
    tadd.add_argument("--tenant", help="the one tenant index this token opens "
                                       "(omit on a hub without tenants)")
    tadd.add_argument("--machine", help="provenance for records written with "
                                        "this token (default mcp-<name>)")
    mtok_sub.add_parser("list", help="names, scopes, tenants and key age (no secrets)")
    trot = mtok_sub.add_parser("rotate", help="replace a token's secret, keeping "
                                              "its name, scopes and tenant")
    trot.add_argument("name")
    trev = mtok_sub.add_parser("revoke", help="delete a token")
    trev.add_argument("name")
    return parser


def _cmd_mcp(args: argparse.Namespace) -> int:
    from . import mcp_auth, mcp_server

    if args.mcp_command in (None, "serve"):
        return mcp_server.serve(
            transport="stdio" if args.stdio else "http", host=args.host,
            port=args.port, allow_non_loopback=args.allow_non_loopback,
            expected_host=args.expected_host)
    try:
        if args.token_command == "add":
            token = mcp_auth.add_token(args.name, args.scope, args.tenant,
                                       args.machine)
            print(token)
            print(f"stored the hash of token {args.name!r} in "
                  f"{mcp_auth.tokens_path()}; the token itself is shown only "
                  "this once", file=sys.stderr)
            return 0
        if args.token_command == "list":
            for entry in mcp_auth.list_tokens():
                print(json.dumps(entry))
            return 0
        if args.token_command == "rotate":
            token = mcp_auth.rotate_token(args.name)
            if token is None:
                print(f"no token named {args.name!r}", file=sys.stderr)
                return 1
            print(token)
            print(f"rotated {args.name!r}: the old secret stopped working now; "
                  "the new one is shown only this once — update every client "
                  "that used it (e.g. the router's env file)", file=sys.stderr)
            return 0
        if mcp_auth.revoke_token(args.name):
            print(f"revoked {args.name!r}")
            return 0
        print(f"no token named {args.name!r}", file=sys.stderr)
        return 1
    except mcp_auth.TokenConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _add_where(parser: argparse.ArgumentParser) -> None:
    """--local / --hub: pin a command to one side when a hub is configured."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--local", dest="where", action="store_const",
                       const="local", help="only this machine's index")
    group.add_argument("--hub", dest="where", action="store_const",
                       const="hub", help="only the hub (AGENT_HISTORY_HUB_URL or AGENT_HISTORY_REMOTE)")


def _add_filters(parser: argparse.ArgumentParser) -> None:
    """Row filters and the per-session cap, shared by search and eval."""
    parser.add_argument("--exclude-agent", action="append", metavar="AGENT",
                        help="leave out an agent (repeatable, or comma-separated)")
    parser.add_argument("--role", action="append", dest="roles", metavar="ROLE",
                        help="only these roles (repeatable, or comma-separated): "
                             "user, assistant, memory, doc, title, attachment, "
                             "instructions, summary, fact")
    parser.add_argument("--subagents", choices=store.SUBAGENT_MODES, default="include",
                        help="subagent transcripts: include (default), exclude, "
                             "or only — their user chunks are a parent's briefs")
    parser.add_argument("--min-chars", type=_nonnegative, default=0, metavar="N",
                        help="skip chunks shorter than N characters (one-line "
                             "prompts, acknowledgements)")
    parser.add_argument("--per-session", type=_positive, metavar="N",
                        help="at most N hits from any one conversation")


def _positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1: {value}")
    return number


def _nonnegative(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value}") from None
    if number < 0:
        raise argparse.ArgumentTypeError(f"must not be negative: {value}")
    return number


def _add_time(parser: argparse.ArgumentParser) -> None:
    """--since / --until / --as-of: a time window over chunk timestamps."""
    parser.add_argument("--since", metavar="WHEN", type=_when,
                        help="only chunks from then on: 2026-10-01, an ISO "
                             "time, today/yesterday, or an age like 30d")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--until", metavar="WHEN", type=_when,
                       help="only chunks up to then (a bare date includes "
                            "the whole day)")
    group.add_argument("--as-of", dest="as_of", metavar="WHEN", type=_when,
                       help="the past as it stood then: --until, and facts "
                            "as they were")


def _when(value: str) -> str:
    """Validate a date bound now (so errors are parser errors, and serve-ssh
    refuses junk), but keep the text: "30d" means 30 days before *use*."""
    try:
        timeaxis.parse_bound(value, end=False)
    except timeaxis.TimeError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def _half_life(value: str) -> str:
    try:
        timeaxis.parse_span(value)
    except timeaxis.TimeError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def _port(value: str) -> int:
    number = int(value)
    if not 0 <= number <= 65535:
        raise argparse.ArgumentTypeError(f"invalid port: {value}")
    return number


def _normalise(argv: list[str]) -> list[str]:
    """Allow `agent-history "query"` as shorthand for `search "query"`."""
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        return ["search", *argv]
    return argv


def _cmd_sources() -> int:
    """Print scan roots, one per line — consumed by scripts/trigger-index.sh."""
    for adapter in adapters.available_adapters():
        for root in adapter.roots():
            print(root)
    return 0


def _cmd_docs(action: str, path: str | None) -> int:
    from pathlib import Path

    listing = config.docs_dirs_file()

    def stored() -> list[str]:
        try:
            return [line for line in
                    listing.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        except OSError:
            return []

    if action in ("add", "remove") and not path:
        print(f"error: docs {action} needs a directory path", file=sys.stderr)
        return 1

    if action == "add":
        target = Path(path).expanduser().resolve()
        if not target.is_dir():
            print(f"error: not a directory: {target}", file=sys.stderr)
            return 1
        lines = stored()
        if str(target) in lines:
            print(f"already added: {target}")
            return 0
        config.ensure_data_home()
        listing.write_text("\n".join([*lines, str(target)]) + "\n",
                           encoding="utf-8")
        config.secure_file(listing)
        print(f"added: {target}")
        print("run `agent-history index` (or wait for the next hook) to index it")
        return 0

    if action == "remove":
        target = str(Path(path).expanduser().resolve())
        lines = stored()
        if target not in lines:
            print(f"not in the persisted list: {target}", file=sys.stderr)
            if any(str(d) == target for d in config.docs_dirs()):
                print("(it comes from $AGENT_HISTORY_DOCS_DIRS — unset it there)",
                      file=sys.stderr)
            return 1
        remaining = [line for line in lines if line != target]
        config.ensure_data_home()
        listing.write_text(
            "".join(f"{line}\n" for line in remaining), encoding="utf-8")
        config.secure_file(listing)
        print(f"removed: {target}")
        print("already-indexed chunks remain until the file's next edit "
              "refreshes them or a `reindex`")
        return 0

    roots = config.docs_dirs()
    if not roots:
        print("no docs roots configured — add one with: "
              "agent-history docs add <dir>")
        return 0
    persisted = set(stored())
    for root in roots:
        source = "persisted" if str(root) in persisted else "env"
        state = "" if root.is_dir() else "  (MISSING)"
        print(f"{root}  [{source}]{state}")
    return 0


def _backup_errors() -> tuple:
    from . import backup
    return (backup.BackupError, backup.IntegrityError)


def _each_home(args):
    """The data homes a backup command covers: this one, one tenant, or all."""
    if getattr(args, "tenant", None):
        if not config.tenant_dir(args.tenant).is_dir():  # also validates the name
            raise ValueError(f"no tenant {args.tenant!r} under {config.tenants_root()}")
        yield args.tenant
        return
    if getattr(args, "all_tenants", False):
        root = config.tenants_root()
        names = sorted(p.name for p in root.iterdir()
                       if p.is_dir() and config.valid_tenant(p.name)) if root.is_dir() else []
        if not names:
            raise ValueError(f"no tenants under {root}")
        yield from names
        return
    yield None


def _cmd_backup(args) -> int:
    import contextlib
    import json

    from . import backup

    action = args.backup_action or "create"
    code = 0
    try:
        homes = list(_each_home(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for tenant in homes:
        scope = config.tenant_home(tenant) if tenant else contextlib.nullcontext()
        with scope:
            if len(homes) > 1 or tenant:
                print(f"== {tenant or 'this machine'}  ({config.data_home()})")
            try:
                code = max(code, _backup_one(args, action, backup, json))
            except backup.BackupError as exc:
                # One tenant's trouble must not stop the others.
                print(f"error: {exc}", file=sys.stderr)
                code = 1
    return code


def _backup_one(args, action: str, backup, json) -> int:
    if action == "create":
        made = backup.snapshot("manual", kind="manual", label=getattr(args, "label", None))
        if made is None:
            print(f"nothing to back up in {config.data_home()}")
            return 0
        manifest = backup.read_manifest(made)
        for name, entry in manifest["files"].items():
            print(f"  {name:18} {entry['bytes'] / 2**20:8.1f} MB  integrity "
                  f"{entry['integrity']}")
        print(f"backup: {made}")
        return 0
    if action == "list":
        found = backup.backups()
        if args.as_json:
            print(json.dumps([{"path": str(p), **m} for p, m in found], indent=2))
            return 0
        if not found:
            print(f"no backups in {backup.root()}")
        for path, manifest in found:
            size = sum(e.get("bytes", 0) for e in manifest.get("files", {}).values())
            kind = "manual" if manifest.get("manual") else "auto"
            print(f"{path.name:52} {kind:6} {size / 2**20:8.1f} MB  "
                  f"v{manifest.get('version')}  {manifest.get('reason')}")
        return 0
    if action == "check":
        against = None if args.against == "none" else args.against
        report = backup.check(against=against, quick=args.quick)
        if args.as_json:
            print(json.dumps({**report.as_dict(), "ok": report.ok(args.no_loss)}, indent=2))
        else:
            backup.print_report(report, no_loss=args.no_loss)
        return 0 if report.ok(args.no_loss) else 1
    if action == "confirm-pairing":
        info = backup.pairing_required()
        if not backup.confirm_pairing():
            print(f"{config.data_home()}: no restore is waiting for re-pairing")
            return 0
        print(f"{config.data_home()}: re-pairing confirmed after the restore from "
              f"{info.get('restored_from')}; `mcp serve` may start")
        return 0
    path = backup.resolve(args.name)
    if action == "verify":
        problems = backup.verify(path)
        for name in backup.damaged(backup.read_manifest(path)):
            print(f"note: {name} was already damaged when backed up (kept as it was)")
        for line in problems:
            print(f"PROBLEM: {line}")
        print(f"{path.name}: {'intact' if not problems else 'DAMAGED'}")
        return 0 if not problems else 1
    if action == "delete":
        if not args.yes:
            print(f"would delete backup {path}. re-run with --yes to do it.")
            return 0
        import shutil
        shutil.rmtree(path)
        print(f"deleted {path}")
        return 0
    if action == "restore":
        manifest = backup.read_manifest(path)
        if not args.yes:
            bad = backup.damaged(manifest)
            good = [name for name in manifest["files"] if name not in bad]
            print(f"would restore {', '.join(good) or 'nothing'} from {path.name} "
                  f"(made {manifest.get('created')}, v{manifest.get('version')}), after "
                  "backing up what is there now. re-run with --yes to do it.")
            for name in bad:
                print(f"would skip {name}: its copy was damaged when backed up, so the "
                      "live one is left as it is.")
            if backup.TOKEN_FILE in manifest.get("extras", []):
                print(f"the token file is not restored (it would revive revoked "
                      f"tokens); it is in {path / backup.TOKEN_FILE} if needed.")
            if backup.INBOX in manifest.get("extras", []):
                target = args.inbox or config.inbox_dir()
                print(f"would put back missing hub inbox files into "
                      f"{target or '(AGENT_HISTORY_INBOX is not set)'}, and re-queue "
                      "batches indexed after the backup was made.")
                recorded = manifest.get("inbox")
                if target and recorded and not args.inbox \
                        and not backup._same_path(recorded, target):
                    print(f"refused as it stands: the backup's inbox was {recorded}; "
                          "pass --inbox <path> to restore its files elsewhere.")
            print("after restoring, `mcp serve` refuses to start until re-pairing is "
                  "confirmed (`agent-history backup confirm-pairing`).")
            return 0
        from pathlib import Path

        inbox = Path(args.inbox).expanduser() if args.inbox else None
        before = backup.restore(path, inbox=inbox)
        if before:
            print(f"backup of the replaced data: {before}")
        print("re-pairing required: re-issue (or check) MCP tokens and machine "
              "pairings, then run `agent-history backup confirm-pairing`; until then "
              "`mcp serve` refuses to start.")
        report = backup.check(against=path)
        backup.print_report(report)
        return 0 if report.ok(no_loss=True) else 1
    return 1


def _cmd_purge(args) -> int:
    tenant = getattr(args, "tenant", None)
    if tenant:
        # On a hub each tenant is its own index file; purge reaches exactly
        # one, the same way search and the MCP server open one.
        try:
            config.tenant_dir(tenant)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        with config.tenant_home(tenant):
            if not config.db_path().exists():
                print(f"error: tenant {tenant!r} has no index here", file=sys.stderr)
                return 1
            print(f"tenant: {tenant}  ({config.data_home()})")
            args.tenant = None
            return _cmd_purge(args)
    try:
        db = store.open_for_maintenance()
    except store.StoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        rows = store.purge_targets(
            db, cwd=args.cwd, session=args.session, agent=args.agent,
            everything=args.everything)
    finally:
        pass
    if not rows and not (args.cwd or args.session or args.agent or args.everything):
        print("purge needs a target: --cwd, --session, --agent, or --all",
              file=sys.stderr)
        return 1

    target = "the ENTIRE index" if args.everything else "matching chunks"
    if args.session:
        # --session reaches every session linked to the one named, so say
        # exactly which ids that covers before anything can be deleted.
        linked = store.purge_session_ids(db, args.session)
        if len(linked) > 1:
            print(f"--session {args.session} covers {len(linked)} linked id(s):")
            for kind, value in linked:
                print(f"  {kind:8} {value}")
    if not args.yes:
        print(f"would delete {len(rows)} chunk(s) ({target}).")
        print("this is permanent and cannot be undone. re-run with --yes to do it.")
        return 0
    if not rows:
        print("purged 0 chunk(s): nothing matched.")
        return 0
    from . import backup

    with backup.guarded("purge", erases=True):
        removed = store.purge(db, rows)
    print(f"purged {removed} chunk(s) — deleted from the index.")
    return 0


def _cmd_import(kind: str, path: str, *, dry_run: bool) -> int:
    from pathlib import Path

    from .adapters.claude_ai import ClaudeAiExport

    root = Path(path).expanduser()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 1
    return index.run_import(ClaudeAiExport(root), dry_run=dry_run)


def _cmd_strict(action: str) -> int:
    if action == "status":
        on = config.strict_enabled()
        print(f"strict: {'ON' if on else 'off'}")
        if on:
            print("  injection: default OFF, and when on, current project only")
            print("  note: index-at-rest controls still apply — strict narrows"
                  " behaviour, it does not de-scope the stored data")
        print(f"  toggle: agent-history strict {'off' if on else 'on'}"
              "   (or AGENT_HISTORY_STRICT=1)")
        return 0
    config.ensure_data_home()
    marker = config.strict_path()
    if action == "on":
        marker.touch()
        config.secure_file(marker)
        print("strict: ON — injection now defaults off and scopes to the "
              "current project.")
        print("run `agent-history inject on` to enable scoped injection.")
    else:
        marker.unlink(missing_ok=True)
        print("strict: off")
    return 0


def _cmd_doctor() -> int:
    print(f"data home:  {config.data_home()}")
    print(f"index:      {config.db_path()}")
    print(f"ollama:     {config.ollama_url()}")
    print(f"model:      {config.model()}")
    inj = "on" if config.inject_enabled() else "off"
    print(f"inject:     {inj}"
          + ("  (strict: project-scoped)" if config.strict_enabled() else ""))
    print("redact:     " + ("on — secrets are replaced at ingest" if config.redact_enabled()
                             else "off — secrets are indexed verbatim "
                                  "(AGENT_HISTORY_REDACT=on or strict to enable)"))

    print(f"machine:    {config.machine_id()}")
    if config.hub_mode():
        print(f"hub:        THIS install is a hub (inbox {config.inbox_dir()}; "
              "redaction forced)")
    try:
        dests = config.destinations()
    except config.DestinationError as exc:
        dests = []
        print(f"ship to:    MISCONFIGURED — {exc}")
    for line in ship.status_lines(dests):
        print(f"ship to:    {line}" if not line.startswith("  ") else f"           {line}")
    for dest in dests:
        print(f"ship policy: {ship.policy_line(dest)}")
    if remote.describe():
        print(f"search hub: {remote.describe()}")

    ok, detail = embed.reachable()
    print(f"ollama up:  {'yes' if ok else 'NO'} ({detail})")

    if not store.extensions_supported():
        print("sqlite-vec: UNAVAILABLE — this Python cannot load SQLite extensions")
        print()
        print(store.EXTENSION_HELP)
        return 1
    print("sqlite-vec: loadable")

    detected = adapters.available_adapters()
    if detected:
        for adapter in detected:
            roots = ", ".join(str(r) for r in adapter.roots())
            print(f"adapter:    {adapter.name} -> {roots}")
    else:
        print("adapter:    none detected")

    # Auto-detected adapters are rightly silent when absent, but DOCS_DIRS is
    # an explicit statement of intent — a typo there must not just quietly
    # index nothing.
    for missing in (d for d in config.docs_dirs() if not d.is_dir()):
        print(f"docs:       WARNING configured root does not exist: {missing}")

    if not config.db_path().exists():
        print("index:      not built yet — run: agent-history index")
        return 0 if ok else 1

    try:
        db = store.open_for_read()
    except store.StoreError as exc:
        print(f"index:      ERROR {exc}")
        return 1

    info = store.stats(db)
    print(f"chunks:     {info['total']}")
    for agent, count in info["per_agent"].items():
        print(f"              {agent}: {count}")
    if len(info["per_machine"]) > 1:
        for name, count in info["per_machine"].items():
            print(f"              @{name}: {count}")
    print(f"built with: {info['model']} ({info['dimension']}-dim)")
    last = store.get_meta(db, "redact_last")
    if last:
        try:
            data = json.loads(last)
            counts = data.get("counts") or {}
            summary = (", ".join(f"{n} {cls}" for cls, n in
                                 sorted(counts.items(), key=lambda kv: -kv[1]))
                       or "none")
            print(f"redacted:   last index run ({data.get('at', '?')}): {summary}")
        except (ValueError, AttributeError):
            pass
    print("            stored chunks are not rechecked here — run: agent-history scrub")

    stamp = config.stamp_path()
    if stamp.exists():
        when = datetime.datetime.fromtimestamp(stamp.stat().st_mtime)
        print(f"last index: {when.isoformat(timespec='seconds')}")
    return 0 if ok else 1


def _cmd_notes(args: argparse.Namespace) -> int:
    from . import notes

    action = args.notes_action
    if action == "add":
        try:
            source = notes.make_source(
                chat_url=args.chat_url, duet_channel_id=args.duet_channel,
                duet_message_id=args.duet_message, session_id=args.session_id,
                machine=(args.session_machine or config.machine_id())
                if (args.session_id or args.job_id) else None,
                job_id=args.job_id)
            note = notes.build(title=args.title, summary=args.summary, source=source,
                               decisions=args.decisions, findings=args.findings,
                               links=args.links, span_start=args.span_start,
                               span_end=args.span_end, corrects=args.corrects)
        except notes.NoteError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"{note['note_id']}: {notes.save(note)}")
        return 0
    if action == "search":
        try:
            hits = notes.search(" ".join(args.query), k=args.k, mode=args.mode)
        except notes.NoteError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.as_json:
            print(json.dumps(hits, ensure_ascii=False, indent=1))
            return 0
        if not hits:
            print("no notes match")
        for n, hit in enumerate(hits, 1):
            show = hit["show"]
            print(f"#{n}  {hit['created_at']}  {hit['note_id']}  @{hit['machine']}")
            print(f"    {hit['title']}")
            if show:
                print(f"    show: {show['session']}"
                      + (f" --around {show['around']}" if show.get("around") else ""))
            print()
        return 0
    if action == "sweep":
        return notes.sweep(idle_minutes=args.idle_minutes, summarizer=args.summarizer,
                           session=args.session, dry_run=args.dry_run)
    if action == "ship":
        return notes.ship_outbox()
    if action == "scrub":
        pattern = sys.stdin.read().rstrip("\n") if args.pattern == "-" else args.pattern
        try:
            done = notes.scrub(args.note_id, pattern, args.reason)
        except notes.NoteError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"{done['note_id']}: {done['replacements']} replacement(s) in "
              f"{', '.join(done['fields'])}; {done['archive_files']} archive file(s) "
              f"rewritten; audit record added")
        return 0
    if action == "migrate-records":
        return notes.migrate_records(apply=args.yes)
    if action == "audit":
        for entry in notes.audit_log():
            print(f"{entry['at']}  {entry['action']}  {entry['note_id']}  by "
                  f"{entry['actor']}  ({entry['replacements']} in "
                  f"{', '.join(entry['fields'])})  {entry['reason']}")
        return 0
    if action == "index":
        return notes.index_inbox()
    if action == "hook":
        return notes.hook_session_end()
    return 1


def main(argv: list[str] | None = None) -> int:
    # Hooks and cron redirect stdout to a log file, which makes Python
    # block-buffer it. Without this, a long index writes nothing for minutes and
    # looks hung.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass

    parser = _build_parser()
    args = parser.parse_args(_normalise(list(sys.argv[1:] if argv is None else argv)))
    # Agent shells (Claude Code, T3 Code, systemd) start without the login
    # profile, so AGENT_HISTORY_REMOTE was unset there: `search` fell back to
    # a local index that a ship-only machine never builds, and failed. Read
    # the same env file the shipper reads. It only fills unset variables.
    # `serve-ssh` runs on the hub for other machines and keeps its own env.
    if args.command != "serve-ssh":
        config.load_env_file()
    return dispatch(parser, args)


def dispatch(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Run a parsed command. Shared with `serve-ssh`, which parses its own."""
    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "index":
            return index.run()
        if args.command == "reindex":
            return index.run(reindex=True, force=args.force)
        if args.command == "reembed":
            return index.run_reembed()
        if args.command == "sources":
            return _cmd_sources()
        if args.command == "trigger":
            return trigger.run(args.label, if_changed=args.if_changed,
                               foreground=args.foreground)
        if args.command == "sync":
            config.load_env_file()
            return sync.run(sweep=args.sweep, once=args.once)
        if args.command == "notify":
            from . import notify
            return notify.main()
        if args.command == "datadir":
            print(config.data_home())
            return 0
        if args.command == "doctor":
            if args.coverage:
                return coverage.run(as_json=args.as_json,
                                    lag_hours=args.lag_hours)
            if args.as_json:
                parser.error("doctor --json needs --coverage")
            return _cmd_doctor()
        if args.command == "search":
            try:
                window, half_life = search.time_options(
                    args.since, args.until, args.as_of, args.recency)
            except timeaxis.TimeError as exc:
                parser.error(str(exc))
            return search.run(
                " ".join(args.query),
                window=window,
                recency=half_life,
                roles=args.roles,
                exclude_agent=args.exclude_agent,
                subagents=args.subagents,
                min_chars=args.min_chars,
                per_session=args.per_session,
                k=args.k,
                cwd=args.cwd,
                agent=args.agent,
                machine=args.machine,
                exclude_machine=args.exclude_machine,
                mode=args.mode,
                sort=args.sort,
                full=args.full,
                as_json=args.as_json,
                where=args.where,
                tenant=args.tenant,
            )
        if args.command == "show":
            return show.run(args.target, around=args.around,
                            limit=args.limit, as_json=args.as_json,
                            where=args.where, tenant=args.tenant)
        if args.command == "ship":
            return ship.run(dry_run=args.dry_run, backfill=args.backfill,
                            migrate_only=args.migrate, policy_path=args.policy,
                            only=args.only, status=args.status)
        if args.command == "ship-jobs":
            from . import jobs
            return jobs.run(args.final, dry_run=args.dry_run, wait=args.wait)
        if args.command == "confirm-indexed":
            from . import confirm
            return confirm.run(args.job, as_json=args.as_json, receipt=args.receipt,
                               tenant=args.tenant, local=args.local)
        if args.command == "boat-export":
            from . import boat_export
            from pathlib import Path
            receipt = Path(args.index_receipt) if args.index_receipt else None
            if args.check:
                return boat_export.check(args.job, args.vms, index_receipt=receipt)
            return boat_export.run(args.job, args.vms, allow_empty=args.allow_empty,
                                   wait=args.wait, index_receipt=receipt,
                                   boat=boat_export.Boat(timeout=args.boat_timeout))
        if args.command == "notes":
            return _cmd_notes(args)
        if args.command == "serve-ssh":
            from . import serve_ssh
            return serve_ssh.run(args.tenants)
        if args.command == "sessions":
            return recent.run(limit=args.limit, cwd=args.cwd,
                              agent=args.agent,
                              include_pseudo=args.include_pseudo,
                              as_json=args.as_json)
        if args.command == "serve":
            return viewer.run(port=args.port)
        if args.command == "mcp":
            return _cmd_mcp(args)
        if args.command == "fact":
            from . import facts
            return facts.run(args)
        if args.command == "eval":
            from . import evaluate
            return evaluate.run(args.queries, k=args.k, mode=args.mode,
                                recency=args.recency, as_json=args.as_json,
                                details=args.details,
                                filters=dict(roles=args.roles,
                                             exclude_agent=args.exclude_agent,
                                             subagents=args.subagents,
                                             min_chars=args.min_chars,
                                             per_session=args.per_session))
        if args.command == "inject":
            if args.action == "run":
                return inject.run_hook()
            if args.action == "toggle":
                return inject.toggle()
            if args.action in ("on", "off"):
                return inject.set_enabled(args.action == "on")
            return inject.status()
        if args.command == "docs":
            return _cmd_docs(args.action, args.path)
        if args.command == "purge":
            return _cmd_purge(args)
        if args.command == "strict":
            return _cmd_strict(args.action)
        if args.command == "scrub":
            return scrub.run(yes=args.yes)
        if args.command == "relabel":
            from . import relabel
            return relabel.run(apply=args.apply)
        if args.command == "backup":
            return _cmd_backup(args)

        if args.command == "import":
            return _cmd_import(args.kind, args.path, dry_run=args.dry_run)
    except (store.StoreError, embed.EmbedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except _backup_errors() as exc:
        from . import backup
        if isinstance(exc, backup.BackupError):
            print(f"error: backup failed, so nothing was changed: {exc}\n"
                  "  (AGENT_HISTORY_AUTO_BACKUP=0 runs without one)", file=sys.stderr)
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
