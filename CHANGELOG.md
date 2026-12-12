# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Versions before 0.4.1 were released during initial development and are recorded
here for context; the repository history was squashed before publication, so
they have no corresponding tags.

## [Unreleased]

### Added
- **Ship to http hubs.** `AGENT_HISTORY_HUB_URL` (and named
  `AGENT_HISTORY_HUB_URL_<NAME>`) adds destinations that `POST /v1/batches`
  to a local manager such as SessionHull's `shull serve`: loopback-only plain
  http, a bearer token read from a `0600` file, exact `Host`, no `Origin`,
  `Idempotency-Key` = sha256 of the body. A batch settles only on a `200`
  receipt whose sha256 matches (`duplicate` true or false); a lost reply is
  retried with the same bytes and settles once; `503`/connection errors
  wait for the next run; `422` holds with back-off (shown as a likely
  machine id mismatch); `413` splits the batch in halves down to single
  lines, and a single line still refused is set aside and never collected
  again. A batch gone from an http outbox without a receipt is collected
  again, never counted as shipped.
  An http batch holds only lines the hub's FORMAT 1 validator accepts:
  transcripts only (never fact, note or job records, whatever the policy),
  `cwd`/`origin` always strings; anything else is recorded as refused and
  never poisons a batch.
- **Per-destination ship state.** Each destination has its own outbox and
  state (`outbox-<name>/`, `ship-<name>.db`, both in backups), so a second
  hub gets its own copy. The rsync destination keeps `outbox/` and
  `ship.db`: existing machines move nothing and re-send nothing.
- **Ship policy per destination**: an allow-list of agents and projects,
  applied to the preview, backfill, `sync`, queueing and every retry.
  `AGENT_HISTORY_SHIP_POLICY_<NAME>` for one destination,
  `AGENT_HISTORY_SHIP_POLICY` for every http destination, `ship --policy
  FILE` for the http destinations being shipped (and the rsync one only with
  `--to ssh`). http destinations ship nothing without one; the rsync
  destination is filtered only by `AGENT_HISTORY_SHIP_POLICY_SSH` or
  `--to ssh --policy`, so a policy for a new hub never narrows the existing
  one. `~` matches only this account's own home, a `..` segment is never
  allowed, and a changed policy restarts that destination's backfill.
- `ship --status` and `ship --to NAME`; `doctor` lists every destination
  with its waiting and held batches.
- Redaction patterns for Boat API keys and age secret keys.
- **Read an http hub.** With `AGENT_HISTORY_HUB_URL` and a read token in
  `AGENT_HISTORY_HUB_READ_TOKEN_FILE`, `search` and `show` use
  `POST /v1/search` and `POST /v1/show` through the local manager instead of
  `AGENT_HISTORY_REMOTE` (http wins when both are set). Fusion, labels,
  `--local` / `--hub` and the local fallback on an offline, locked or
  refusing hub are as over ssh. Options the hub does not take are applied to
  its rows, except `--mode` and `--tenant`, which are reported.
  Each hub row is type-checked field by field: a malformed row is left out
  with one note (all of them malformed: the hub counts as unavailable), text
  is cut at 1 Mi characters. When rows the hub sent are filtered out here
  (this machine's own in a merged search, excluded machines, `--since`,
  roles, the length floor, the per-session cap) and fewer than k remain, one
  note says how many and why: the hub sends at most 20. A blank query or
  filter is refused locally. `fact --hub` over an http-only hub says facts
  are not supported there in M1.
  A merged search sends this machine (and any `--exclude-machine`) as
  `exclude_machine`, so the hub fills its 20 with other machines' rows.
- Human-format `search` and `show` output writes C0/C1 control characters
  as `\xNN` and bidi overrides and isolates as `\uNNNN`, so transcript or hub
  text cannot drive the terminal or reorder what is shown. The message body
  keeps its newlines and tabs; every other field (machine, cwd, agent, ...)
  is printed on one line, with newline, tab and U+2028/2029 escaped too.
  `--json` is unchanged.
- `agent-history mcp serve --expected-host HOST[:PORT]`
  (`AGENT_HISTORY_MCP_EXPECTED_HOST`): behind a proxy, accept exactly that one
  Host, refuse any Origin header, and hand the MCP SDK a loopback Host so
  `initialize` works without `421`. Off by default.
- An `ingest` token scope, distinct from `read` and `write`. It opens no MCP
  tool: the HTTP front door answers `403` and stdio refuses it.
  **Upgrade the hub's MCP server before adding an `ingest` token**: an older
  server reads `ingest` as an invalid scope, ignores the new file, and refuses
  to start on its next restart.
- **One validator for uploaded batches** (`wire.validate_batch`), with the
  rules of SessionHull's gateway (`gateway/records.py` at 111b055; a parity
  test runs both on the same cases). A gateway calls it on the raw body
  before writing anything: a batch over 1 MiB is refused with `413`, and any
  line that fails refuses the whole batch with `422`, naming the line. The
  machine comes from the uploader's token, so a line claiming another one
  refuses the batch; only transcript lines pass (no `summary` lines, job
  records, or fact/note/job agents), so an upload can never create a note, a
  fact or a job. The inbox reader has an `upload` mode that reads each batch
  this way, whole or not at all (a refused batch is neither indexed nor
  retired); its default `legacy` mode reads today's rsync batches exactly as
  before. `ship` checks http lines against the same rules at queue time,
  less the machine check.
- `agent-history backup confirm-pairing`: after a restore, records that MCP
  tokens and machine pairings were re-issued or checked, so `mcp serve` may
  start again (see Operators).

### Changed
- On a hub (`AGENT_HISTORY_HUB=1`), `reindex` counts chunks shipped from
  another machine as existing only in the index, so it refuses without
  `--force`. Before, an origin path that happened to exist on the hub made
  them look rebuildable.
- Batches are also capped at 1 MiB of encoded bytes (newlines included). A
  record over that alone is refused for http destinations, and still travels
  alone to the rsync hub.
- `cwd`, `origin`, aliases and extra metadata are redacted on the wire, not
  only the text. For http destinations (and the rsync one with
  `AGENT_HISTORY_SHIP_TILDE_HOME=1`) a leading home directory is written as
  `~`; `--cwd` filters given a full home path also match that form.
- `initialize` instructions follow the caller's scope: a read-only token is
  told only about read tools. Tokens with write scope get the same text as
  before, and every token keeps its current tool list.
- The token file is re-read when it is replaced or chmodded even if its size
  and mtime are unchanged (device, inode, ctime, mode and owner are compared).
- On a hub (`AGENT_HISTORY_HUB=1`), a token file that turns invalid, unsafe or
  unreadable revokes every token at once until a valid file is back. The hub
  MCP unit template now sets `AGENT_HISTORY_HUB=1`.
- Embedding stays serial: one chunk at a time, in order, each stored before
  the next. A second embedding run in the same process is refused rather
  than interleaved, and a vector whose dimension differs from the index's
  stops the run before it is stored (what was stored so far stays).
- The index records its vector format (`vec0/float32/l2/v1`). An index from
  before this opens as usual and is stamped on its first write; an index
  recording another format is refused for writing, before any migration,
  and `reset` clears the stamp.

### Operators
- **Re-pairing after `backup restore`.** On a hub (`AGENT_HISTORY_HUB=1`) or
  any HTTP `mcp serve`, the re-pairing lock is checked when the server
  starts: a restore on a live hub keeps serving until the next restart, and
  then the unit fails (with `Restart=on-failure` it keeps retrying and
  failing) until `agent-history backup confirm-pairing` is run. Restoring
  any tenant blocks the shared server. A restore that fails part-way sets
  no lock. Local stdio `mcp serve` (a laptop) only prints a warning.
- Automatic backups (before an operation or a new version's first write)
  no longer copy the hub inbox's `.processed` archive or count it against
  free space; the manifest lists it by name, count and bytes. Backups made
  with `backup create` still copy it.
- `backup restore` refuses, before writing anything, when the configured
  inbox is not the one the backup was made from; `--inbox <path>` restores
  its inbox files there instead. It re-queues batches that were indexed
  after the backup (and so are missing from the restored index) and says
  how many. Run under sudo, directories and files it creates in the inbox
  take the inbox root's owner, and directories its mode.
- A backup's manifest now lists every file that is not a store (a hub's
  inbox with its pending batches, notes and facts; every outbox, including
  `outbox-<name>/`; the token file) with its size and SHA-256, and `backup
  verify` checks them.
- `backup restore` refuses, before writing anything, a backup that fails
  `verify` (a damaged or altered file) and one whose stores record a vector
  format this version does not write. It puts back missing inbox files only.
- `backup restore` never restores the MCP token file, which would revive
  revoked or rotated tokens; the backup keeps a copy to restore by hand.
- `backup restore` also re-queues notes and facts archived under
  `.processed/<machine>/notes|facts/` after the backup, so the restored
  notes and facts stores get them back on the next run (they dedup by id).
  A fact that reached the hub after that backup and was then removed with
  `fact forget` comes back with it (forget does not touch `.processed`), as
  restoring the store brings back anything forgotten that the backup holds;
  forget it again after restoring. Scrubbed notes come back scrubbed.
- `backup restore` writes into the inbox only through directory
  descriptors opened without following links (the shipper can write there
  while a root restore runs). A link anywhere below the inbox, such as a
  symlinked `inbox/<machine>`, is skipped and named in a warning instead of
  being followed, and it no longer fails the restore after the stores are
  written; how many files were left in `.processed`, and where, is
  printed. A pending batch the restore could not put back is re-queued from
  the archive or counted there, never silently lost. An inbox root that is
  itself a symlink is refused before anything is written. A batch pending
  at backup time and indexed since is no longer queued twice.

## [0.21.1] — 2026-12-11

### Fixed
- A POSIX origin with a literal backslash in a directory name
  (`~/.claude-team\west`) keeps its profile label: drive-letter and UNC
  origins and backslash-only relative or drive-less paths are read as
  Windows paths; anything with a forward slash is POSIX.

## [0.21.0] — 2026-12-11

### Added
- **Every Codex account is indexed.** The Codex adapter now reads every
  `~/.codex*/sessions` home (`~/.codex`, `~/.codex-boat`, ...) plus
  `$CODEX_HOME/sessions` when it points elsewhere, on this side and in the
  WSL Windows profile, the way Claude Code profiles already were. A Windows
  profile that only has a second Codex account is now found too.
  `AGENT_HISTORY_CODEX` still replaces discovery, and now takes an
  os.pathsep-separated list, so on WSL with several Windows accounts that
  have Codex sessions you can name yours (the note printed then says so).
- Search, `sessions` and the MCP tools say which Codex account a hit came
  from: `profile` is `codex`, `codex-boat`, ... in `--json` output, and text
  output tags non-default accounts as `codex[codex-boat]/user`. Like the
  Claude profile it is read from the stored path, so no schema change or
  reindex is needed.

### Fixed
- A profile directory reached two ways (a symlinked `sessions/`, as in T3
  Code's Codex "shadow home", or a symlinked whole profile) is read once, and
  the spelling kept is the real directory rather than the alias, so the
  profile name read from it is the real one. A spelling whose home carries
  the profile name wins over one that does not (`~/.codex-boat` linked to
  `/data/boat` with `CODEX_HOME=/data/boat` stays `codex-boat`), and Windows
  directory junctions count as aliases. This applies to Claude Code profiles
  as well.
- The Claude Code and Codex profile is read correctly from a Windows path
  (`C:\Users\me\.claude-org\...`) on any OS, so a Linux hub labels hits
  shipped from Windows machines.

## [0.20.1] — 2026-11-26

### Fixed
- A ship-only machine (no local index) now makes its upgrade backup too:
  `ship`, `ship-jobs` and `sync` check the version stamp before their first
  write to `ship.db`, so `ship.db` and the batches waiting in the outbox are
  copied before a new version touches them.

## [0.20.0] — 2026-11-25

Time-aware recall, curated facts, search narrowing, and a backup before
every write that could lose history.

### Added
- **Backups before every risky write, and an integrity check.** The first
  write by a new version (a schema upgrade) and every command that deletes or
  rewrites rows (`reindex`, `reembed`, `purge`, `scrub`, `relabel`, `notes
  migrate-records`, `fact forget`) first copy every store in the data home
  with SQLite's backup API, plus the token file and the not-yet-shipped
  outboxes. Each backup's `manifest.json` records sizes, SHA-256, `PRAGMA
  integrity_check` and per-table row counts; the copy is renamed into place
  only when whole. The operation runs only if the backup succeeded (no free
  space, no change), and is followed by a check of the live data that names
  the backup to restore if it fails. `agent-history backup` makes one by hand
  and has `list`, `check` (corruption, chunks vs full-text vs vectors, and
  any table with fewer rows than a backup; `--no-loss` makes that fatal),
  `verify`, `restore` (backs up what it replaces first; leaves the token file
  alone) and `delete`; `--tenant`/`--all-tenants` on a hub. A damaged store
  is copied and flagged rather than blocking the rest. Kept per data home:
  the last five backups made before operations (`AGENT_HISTORY_BACKUP_KEEP`),
  the last two made before upgrades, and hand-made ones until deleted.
  `AGENT_HISTORY_BACKUP_DIR` puts them on another disk and
  `AGENT_HISTORY_AUTO_BACKUP=0` turns the automatic ones off.
- Writers wait up to five minutes for another connection's lock (was five
  seconds), so a backup in progress delays an index run instead of failing
  it.
- **Search narrowing**: `--subagents include|exclude|only` (a subagent's user
  chunks are its parent's brief), `--role` (repeatable or comma-separated),
  `--min-chars`, `--agent a,b` lists and `--exclude-agent`, and
  `--per-session N` to keep one conversation from filling the list. Off by
  default; forwarded to the hub only when used; also in `history_recall`
  (`role`, `exclude_agent`, `subagents`, `min_chars`, `per_session`), the
  viewer (subagents, per session) and `eval`, so a filter can be measured
  before it becomes a default. Facts follow the role, agent and subagent
  filters; `--min-chars` leaves them alone, since a fact is short by design.
  `--per-session` picks hits in relevance order and looks deeper only when
  it dropped some, so a cap that never binds changes nothing. A hub is
  asked an `--agent` list one agent at a time, so an older hub still
  answers it.
- **Time-aware search** (#40 phase 1). `search` takes `--since`, `--until`
  and `--as-of` (an age like `30d`, `today`, a date, or an ISO time; a bare
  date as an upper bound covers the whole day), and `--as-of` never returns a
  newer chunk. `--recency <half-life>` reweights relevance by
  0.5^(age / half-life) and shows each hit's factor; off by default, so
  default ranking is unchanged. The same options reach the hub (as absolute
  UTC instants, sent only when used), `history_recall` (`since`, `until`,
  `recency`) and the viewer.
- **Curated facts with valid time** (#40 phase 2). `agent-history fact
  set|retire|get|list|forget|ship|index` keeps the current value of a thing
  with the values it replaced, in `facts.db`; `get --as-of` walks back and
  `--history` prints the timeline. Matching current facts lead search results
  (role `fact`, above the k transcript hits) and context injection. Facts are
  shipped redacted to `inbox/<tenant>/<machine>/facts/` and stored by the
  hub's indexer; `fact get|list` merge the hub's with this machine's; MCP
  gains `history_fact` (write) and `history_fact_get` (read); `serve-ssh`
  allows read-only `fact get|list`.
- **"Possibly superseded" hints** (#24). Among one search's hits, an older
  hit is flagged when a newer hit from another session gives a different
  ssh target, IPv4 address, `~/.ssh` key or `name x.y.z` version for the same
  thing and no longer names the old one. Shown in CLI and JSON
  (`superseded_hint`), the viewer, `history_recall` and injected context;
  `AGENT_HISTORY_SUPERSEDE_HINTS=0` turns it off.
- **Injection age controls.** `AGENT_HISTORY_INJECT_MAX_AGE` (never inject
  older excerpts) and `AGENT_HISTORY_INJECT_RECENCY` (order candidates by
  relevance x recency), both off by default. Current facts inject even when
  the embedder is down.
- **`agent-history eval`**: hit@1, recall@k and MRR over a JSONL file of
  queries with known answers, per mode (`--mode all`) and optionally with a
  recency half-life, against this machine's index.
- **`agent-history mcp token rotate`** replaces a token's secret in place;
  `token list` now shows `created`, `rotated` and `age_days`.
- **`purge --tenant NAME`** reaches one tenant's index on a multi-tenant hub.
- **Grok CLI adapter** (`grok`): reads `~/.grok/sessions/*/*/updates.jsonl`
  (WSL and Windows homes), joining ACP message chunks into messages. Never
  opens `auth.json`.
- **Gemini CLI adapter** (`gemini-cli`): reads `~/.gemini/tmp/*/chats/*.jsonl`,
  skipping the `<session_context>` scaffolding message.
- **T3 Code adapter** (`t3code`): reads T3's `statev2.sqlite` thread store, but
  only threads whose provider has no native adapter (today Antigravity, whose
  own conversation files are encrypted), so Claude/Codex/Grok/Hermes threads
  are not indexed twice. Records are filed under the provider driver
  (`--agent antigravity`); the origin keeps `t3code:<instance>`.
- Hermes profiles in the Windows home (`C:\Users\<you>\.hermes-t3`) are found
  from WSL; WAL databases on a Windows drive fall back to a private copy when
  they cannot be opened read-only in place.

### Changed
- `purge`, `scrub` and `fact forget` keep a backup of what they remove (see
  above); delete it to erase the data everywhere, or run with
  `AGENT_HISTORY_AUTO_BACKUP=0`.
- `backup`, `fact` and `eval` are subcommands now, so a bare query starting with
  one of them (`agent-history fact check auth`) needs `search` or quotes.
- The README names the cost of verbatim recall — stale statements come back
  too — and what the time axis does and does not do about it (#14).

### Fixed
- **Every command reads `~/.config/agent-history/env`**, not only `sync`.
  Shells that agents start (Claude Code, T3 Code, systemd) skip the login
  profile, so `AGENT_HISTORY_REMOTE` was unset there and `search` failed with
  "no index" on a machine that only ships. Set variables still win;
  `serve-ssh` is unchanged.

## [0.19.0] — 2026-11-19

Two read-only commands for checking what the index holds.

### Added
- **`agent-history doctor --coverage`** — what is on disk versus what reached
  the index, per source (Claude Code roots incl. the WSL→Windows profile and
  extra dirs, Codex, OpenCode, Hermes, OpenClaw, docs): counts on disk and
  indexed, indexed files now gone from disk, and newest source mtime against
  newest indexed timestamp with a lag warning (`--lag-hours`, default 6). It
  flags suspect transcripts — 0-byte, last line not valid JSON (torn by a
  crash), and near-empty session stubs — showing the remote-control
  `bridgeSessionId` where it can be found so they can be re-fetched, and lists
  the surfaces no adapter can see. Only this machine's chunks count, so a
  hub's copies never make a local source look covered, and indexed sources
  whose whole directory is gone are still listed. Strictly read-only
  (`mode=ro`); `--json` for scripts; exits 1 when something needs attention
  or there is no index. (#28)
- **`agent-history sessions`** lists the most recently active sessions,
  newest first — one line each with last-active time (local), agent (tagged
  with a non-default Claude Code profile, `claude-code[claude-org]`, and
  `@machine` for another machine's sessions in a hub index), session id,
  directory, and the first user prompt. `-n/--limit` (default 20), `--agent`, `--cwd`
  substring, `--json`. Memory files, docs, and Claude Code subagent
  transcripts (by path or by their 0.18 subagent label) are hidden by
  default (they share session ids without being
  conversations; a subagent's chunks would otherwise bump its parent's
  activity and replace its first prompt); `--all` includes them (#28).

## [0.18.1] — 2026-11-19

### Fixed
- **Secrets that straddle a chunk boundary are now redacted by `scrub` and
  `ship --backfill-from-index`** (#35).
  Stored chunks are rejoined into whole records (same origin, session,
  timestamp, role, machine and subagent; consecutive ids and an exact 200-char overlap,
  or the provenance columns where present), redacted whole, then cut back into
  their windows. Secrets longer than the overlap that straddle a chunk
  boundary (JWTs, PEM keys, long bearer tokens) are no longer missed.
  Backfill now ships the stitched record, so the hub dedups it against the
  same message shipped from an on-disk transcript. Chunks that cannot be
  stitched fall back to per-chunk redaction plus a safety net: a 40+ char
  base64 run touching a chunk edge becomes `[REDACTED:fragment]`.
  Backfilled records keep their subagent labels and fork links.

## [0.18.0] — 2026-11-18

The release line, with near-real-time sync merged in. Builds that reported
0.17.0 were pre-release snapshots of different branches; this is the first
version where `main`, the release branch and the installs agree.

### Added
- **Every Claude Code config profile is indexed.** Sessions from a second
  account (`CLAUDE_CONFIG_DIR=~/.claude-org`, or any `~/.claude-<name>`) were
  invisible unless the directory was added by hand. The Claude Code adapter
  now scans every `~/.claude*/projects`, plus `$CLAUDE_CONFIG_DIR/projects`,
  on the Linux side and in the WSL Windows profile, reading each directory
  once however it is reached. Project memory files in those profiles are
  indexed too. `AGENT_HISTORY_PROJECTS` still overrides discovery and
  `AGENT_HISTORY_EXTRA_DIRS` still adds to it.
- **Results say which profile a hit came from**: a `profile` field in
  `search --json` and in the MCP `history_recall` results (a name such as
  `claude-org`, never a path), and a `claude-code[claude-org]` tag in text
  output. It is read from the stored origin, so no schema change or reindex is
  needed, and hits from a hub that predates this are tagged on the client.
- **Parent link for fresh-context sessions (Claude Code)**: a session whose
  first user message begins with the line `Parent session id: <uuid>` (what
  Claude desktop's `start_session` briefs should carry) is linked to that
  parent exactly like a fork (`fork_of` / `forks`, late-linked if the parent
  arrives later). Only the first line of the first main-thread user message
  counts, the id must be a lowercase UUID, self-references and subagent files
  are ignored, and a real `forkedFrom` or an existing link to another parent
  is never overwritten. No new wire keys. See README, "Session identity".
- **Subagent labels and fork handling (Claude Code)**: subagent transcripts
  (`<session>/subagents/agent-<id>.jsonl`) still index under the parent
  session, but their chunks now carry `agent_id`, `agent_type` and `sidechain`
  (new nullable columns, added in place). Search shows `[sub:job-researcher
  a74d]` after the role, `show` prefixes the same label, and MCP results
  include the fields. They ship as optional wire keys (format stays 1). Lines a
  forked session copied from its parent (`forkedFrom`) are no longer indexed
  under the fork when the parent's own transcript is indexed too (when it is
  not, or it is empty or unreadable, they are kept: they are the only copy; `ship-jobs` drops `forkedFrom`-tagged copies; a job that records the resumed parent's own session id in `job.json` still ships that parent's own transcript, as plain `--resume` did before this change); the fork is linked to its parent in session metadata
  (`fork_of` / `forks`) instead.
  A fork with no new turns yet has no chunks of its own, so no link is
  recorded until its first new turn is indexed (a link would need an empty
  session row that listings would show). `ship-jobs` ships the subagent
  labels too. Accepted, untested risks (privacy over completeness): a fork's
  copies are dropped when the parent is only partly truncated but still has at
  least one own entry, and a forked job's copied history reaches no session
  when the parent is never shipped from the job box. The labels on the wire are checked against the hub's rules (64 characters of letters, digits and `._:@-`, plus `/` and space for types) and redacted.
- **`agent-history relabel [--apply]`**: fills `agent_id` and `sidechain` on
  subagent chunks indexed before labels existed, from the
  `.../subagents/agent-<id>.jsonl` origin, and `agent_type` when that file
  still exists. Preview by default; local index only. A hub keeps the
  unlabelled copies of chunks it already received (shipping dedups by content
  hash, so a purge and reship does not help): run `agent-history relabel`
  (preview first) on the hub; `agent_type` stays empty for hub rows. Only
  files under an adapter transcript root are read, and only for this
  machine's rows.
- **`agent-history ship-jobs`**: ships `claude -p` job transcripts (Claude
  Code session files and the stream-json `transcript.jsonl`) from
  `AGENT_HISTORY_JOBS_DIR`, tagged with the job id, owning Duet channel and
  Studio task key in the batch name, a per-line `job` object and a header
  record. Jobs read back on an unchanged hub with `history_recall` (text
  mode, by job id) and `history_show(session=<job id>)`.
- **`ship-jobs --final <job_id>`** and the `deploy/claude-jobs/ship-final`
  wrapper: the job runner's last step, exit 0 only when the hub has confirmed
  every record of the job, seal included. User units for a 2-minute timer in
  `deploy/claude-jobs/`.
- `ship`'s batches accept a file-name prefix and extra (redacted) wire fields.
- **`agent-history confirm-indexed --job <job_id>`**: the index gate after
  `ship-final`. Exit 0 when the job's header, seal and every session it lists
  are findable by job id (the same search and show the MCP tools use); 1 not
  yet or partial; 2 config or credential error. Reads the hub over the
  existing read-only `serve-ssh` key (or `--local` on the hub), refuses to run
  as `claude-jobs`, and can
  write its JSON result to a receipt file.
- Job records carry `claude_session_id` (header and seal: `claude_session_ids`)
  and a new `claude` alias kind, so `history_show(session=<Claude session
  uuid>)` resolves to the job on an upgraded hub; `history_recall` and
  `history_show` results list `claude_session_ids`. The seal lists every
  session (`Sessions:`) and uuid (`Claude sessions:`).
- **`agent-history boat-export --job <job_id> <vm_id>...`**: pulls each Boat
  VM's `~/.claude/projects` into the job directory (`vms/<vm_id>/`), verifies
  the copy against the VM's sha256 list, leaves the VM stopped, and ships it
  with `ship-jobs --final`. Exit 0 (safe to delete) only once arrival is
  confirmed and the runner's `confirm-indexed` result in
  `<jobs>/<job_id>/index-confirmed.json` covers the VM; exit 4 = arrived,
  awaiting index confirmation. Never deletes a VM. `--check` re-confirms
  without Boat. VM transcripts read back as `<job_id>/vm/<vm_id>` and carry
  the VM's Claude session uuid.
- **Session notes**, kept apart from transcripts in `notes.db`: `agent-history
  notes add | search | sweep | ship | index | hook`, the MCP tool
  `history_note`, and `history_recall(notes="exclude" | "include" | "only")`
  (default `exclude`, so existing callers see no change). Every note links to
  one source (claude.ai URL, Duet channel + message id, or Claude Code session
  + machine + job id) and is refused without it; notes are append-only
  (triggers refuse UPDATE/DELETE) and redacted at write and again on the hub.
  `notes sweep` writes a note for sessions idle 5 minutes (or at session end),
  covering only what is new since the last note. The summary comes from
  `claude -p --model haiku` with the machine's own Claude login (never
  `ANTHROPIC_API_KEY`), on redacted text, with a marked fallback (first prompt
  + last message) when the call fails.
- `agent-history notes scrub <note_id> --pattern <text|-> --reason …`: the one
  admin exception to append-only. Replaces a leaked secret in one note, its
  full-text entry, embedding and archived copy, and appends an audit record
  that never holds the secret; the triggers still block every other UPDATE
  and DELETE. `notes audit` lists the trail.
- **`history_record` writes notes, not transcript chunks.** Same name,
  arguments and answer (plus `note_id`), with optional `duet_channel_id` +
  `duet_message_id` or `session_id` + `session_machine` (+ `job_id`) for a
  source link; without one the record links to its own chat session. The
  default `history_recall` and `surface="claude-ai-chat"` still return records
  in their old shape, and `history_show(session="claude-ai-chat-…")` reads a
  chat's record trail from the notes store. The hub indexer diverts any
  old-format record line to notes, and `agent-history notes migrate-records`
  (dry run unless `--yes`, with a rollback file) moves existing ones.
- `redact` catches bare 1Password service-account tokens (`ops_…`) and Scribe
  agent keys (`scrb_agt_…`) with no `NAME=` in front. The hub's index unit indexes
  `inbox/<machine>/notes/` into the notes store.
- **Near-real-time sync.** `agent-history-notify` (a hook for Stop,
  SubagentStop, PreCompact, SessionEnd) spools the changed transcript and
  starts a detached `agent-history sync`: single-flight, debounced (first
  change runs at once, a burst collapses into one trailing pass per
  `AGENT_HISTORY_SYNC_INTERVAL`, default 15s), incremental (reads only the
  bytes appended since the offset kept in `ship.db`), indexing and shipping
  just those records. `sync --sweep --once` is the cron safety net. The
  detached syncer reads `~/.config/agent-history/env` for the hub settings.
- `ship --migrate-keys`: aliases already-shipped records under their new
  path-independent keys. Run it once before moving transcripts.

### Changed
- Shipped-record identity no longer includes the transcript's file path
  (except for memory/doc pseudo-sessions), so moving a session between
  project directories re-sends nothing. Records shipped by 0.17.0 are
  recognised through a one-time alias migration (automatic on the next
  `ship`/`sync`).
- `ship-jobs` and `boat-export` compute record digests with the same
  path-independent hash, so their shipped-check matches what `ship` records.

### Fixed
- `import --dry-run` crashed on an undefined `chunk_text`.

## [0.17.0] — 2026-10-15

### Added
- **Hub: one central index that every machine feeds and every session can
  search** (#25). See the README's "Hub (central history)" section and the
  examples in `deploy/`.
- **`agent-history ship`** sends redacted Records to a hub
  (`AGENT_HISTORY_HUB_INGEST`, optional `AGENT_HISTORY_HUB_KEY`). Every record
  is redacted unconditionally, ignoring the local `AGENT_HISTORY_REDACT`.
  New records go into immutable JSONL batches in an outbox and are uploaded
  with `rsync --remove-source-files`; a record is marked shipped only after
  its batch has been delivered, so a failed upload loses and duplicates
  nothing. `--dry-run` reports counts only; `--backfill-from-index` also
  exports chunks already in the local index (watermarked). Overlapping runs
  no-op under a lock, and the SessionEnd/PreCompact `trigger` ships after
  indexing when the destination is set.
- **Machine provenance**: a `machine` column on chunks (added in place, no
  re-embed; old rows count as this machine), `config.machine_id()`
  (`AGENT_HISTORY_MACHINE` or the short hostname), `Record.machine`, a
  `search --machine` filter and `--exclude-machine`, and `@machine` on results
  and in `show` when it is not the local one. `doctor` lists per-machine counts.
- **Hub mode**: `AGENT_HISTORY_INBOX` enables an inbox adapter reading
  `<inbox>/<machine>/*.jsonl` (the machine is the directory name, never a
  field in the file); consumed batches move to `.processed/` only after the
  index run commits. `AGENT_HISTORY_HUB=1` indexes only the inbox and forces
  redaction on.
- **Remote search**: `AGENT_HISTORY_REMOTE=ssh://user@host[:port]` (and
  `AGENT_HISTORY_REMOTE_KEY`). `search` merges local and hub results by
  reciprocal-rank fusion (hub only when there is no local index) and fails
  open with a one-line warning if the hub is unreachable; `show` falls back to
  the hub. `--local` / `--hub` force one side.
- **`agent-history serve-ssh`** for `command="...",restrict` in the hub's
  authorized_keys: only `search` and `show`, validated by the normal parser,
  run in-process, never through a shell.
- **Tenancy**: one index file per tenant (`inbox/<tenant>/<machine>/`,
  `tenants/<tenant>/`), `serve-ssh --tenants a,b` fixes which tenants a read
  key can open (from the forced command, never from the client), `--tenant`
  narrows within that list, multi-tenant searches merge and label results.
- **Session identity** (#28): every session gets a tool-owned, immutable
  `session_uid`, a UUIDv5 over agent, machine and source id (plus the origin
  path for memory/doc pseudo-sessions, so `memory:MEMORY` no longer collides
  across projects). New `sessions` and `session_aliases` tables hold the
  source ids as metadata and aliases. Claude Code remote-control sessions are
  linked to their `cse_…` / `session_…` ids from the transcript's
  `bridge-session` line or `~/.claude/sessions/*.json`; when two sessions
  prove to be one, the earliest stays canonical. `show`, `purge --session`
  and `store.resolve_session()` accept a uid, a raw id or any alias, and
  `search --json` / `show --json` include `session_uid`. Shipped records
  carry `session_uid` and `aliases` (optional fields, wire format still
  `v: 1`). The hub always derives the uid from the sending machine's inbox
  directory and keeps a shipped uid only when it matches, so the inbox
  directory must be named after the machine's `AGENT_HISTORY_MACHINE`.
  Forks are recorded in `sessions.meta` (`fork_of` / `forks`), not as
  aliases. `purge --session` lists every linked uid, raw id and alias it
  reaches before deleting anything.
- **Chunk provenance**: new chunks record `record_id`, `chunk_ordinal`,
  `char_start` and `char_end` (offsets into the source record), groundwork
  for scrubbing secrets that cross a chunk boundary. Existing chunks keep
  NULLs.
- **`agent-history mcp`: the hub over MCP** (#28), for claude.ai through an
  MCP router. Tools: `history_recall` (search, `k` capped at 20, 700-char
  excerpts, no origin paths), `history_show` (a session, at most 50 messages
  of 1500 chars) and `history_record` (append-only chat records: title,
  summary, decisions, findings, links, chat URL, project). Records are
  redacted and written as immutable batches into the tenant's inbox under
  the token's machine name, agent `claude-ai-chat`, so the indexer handles
  them like shipped Records. Streamable HTTP (stateless, JSON responses) on
  127.0.0.1:8765, non-loopback refused without `--allow-non-loopback`;
  `--stdio` for local use. Bearer tokens with `read` or `write` scope and
  exactly one tenant, stored as SHA-256 hashes in a `0600` file
  (`agent-history mcp token add|list|revoke`, reloaded on change) or given
  in the environment; constant-time comparison, 401 before MCP, tool list
  filtered by scope, per-token rate limits. Session ids use `session_uid`
  and `store.resolve_session` when the index has them. Optional dependency:
  `agent-history[mcp]`. Example unit: `deploy/hub/agent-history-mcp.service`;
  draft claude.ai profile instruction: `docs/claude-ai-profile-instruction.md`.

- **`agent-history import claude-ai <export-dir>`** backfills claude.ai chats
  from the official data export (#28). Chat text, conversation titles and
  summaries, extracted attachment text (capped at 100k characters each),
  project docs and instructions, memories and Claude Design chats are indexed
  under agent `claude-ai`, with the conversation uuid as session id and
  `claude.ai` / `claude.ai/project/<name>` as the location. Re-importing a
  newer export adds only new text via the existing content-hash dedup.
  `--dry-run` parses and counts without the index or Ollama. The
  conversations file is streamed, so a 180 MB export parses in ~5 s at
  ~100 MB peak memory.

### Changed
- `reindex` now also refuses (without `--force`) to wipe imported claude.ai
  chunks: no adapter re-reads an export, so the index is their only copy.
- Store rows carry the machine as their eighth column and the canonical
  session uid as their ninth, so the distance now follows at index 9
  (internal; the JSON output gains `machine` and `session_uid`).
- An existing index is upgraded in place on first open: columns and tables
  are added and uids backfilled in one pass (about 3.6 s for a synthetic
  94k-chunk index), with no re-embedding and no deletes.

### Fixed
- **Hybrid search's full-text half works on natural-language queries.** Terms
  were joined with FTS5's implicit AND, so a prose query matched only chunks
  containing every word — usually none — and hybrid search quietly fell back
  to vector-only. Full-text search now takes chunks with every term first,
  then fills up from chunks with any term (BM25-ranked, common stopwords
  skipped, no duplicates). Punctuation-only tokens such as "—" are dropped.
  Exact-identifier queries ("os error 11001") still put exact matches first.
- **Hybrid search fuses a deeper candidate pool.** Each half now contributes
  `max(k × 10, 50)` candidates instead of `k × 2`, so a chunk that is only
  middling in each list can still outrank one that tops a single list.

## [0.16.0] — 2026-10-11

### Added
- **Secret redaction at ingest, opt-in locally** (#23). With
  `AGENT_HISTORY_REDACT=on`, or under `strict` mode, recognised secrets are
  replaced with typed markers like `[REDACTED:aws_access_key]` before anything
  is chunked, hashed or embedded: private-key blocks, Anthropic, OpenAI,
  GitHub, AWS, Slack, Stripe and Google keys, JWTs, `Bearer` tokens, URL
  passwords, and `password=`/`token:`-style assignments. Matches are found on
  the whole record but applied inside the original chunk boundaries, so
  chunks without a secret keep their exact text and hash. Off by default
  because a local index is often the only place a credential can still be
  recalled; anything that leaves the machine is meant to be redacted
  regardless. `doctor` reports the setting and the last index run's
  per-class counts.
- **`agent-history scrub [--yes]`** redacts secrets already in an index:
  preview by default, then rewrites affected chunks in place (text, content
  hash, full-text row, re-embedded vector), including orphaned chunks, and
  deletes any that become duplicates. Idempotent; refuses while a `reembed`
  is staged.

## [0.15.0] — 2026-08-10

### Changed
- **Injection prefers the current directory, cheaply.** Retrieval now uses a
  two-tier distance gate keyed on the prompt's working directory: chunks from
  the current project (the directory or a sub/parent of it) pass the normal
  cutoff, while chunks from *other* projects must clear a tighter
  "near-exact" cutoff (`AGENT_HISTORY_INJECT_CROSS_DIST`, default 14.0). So
  obviously-unrelated other-project matches are dropped up front by simple
  inference — no model call — while a genuinely strong cross-project match
  still comes through. `strict` mode continues to hard-scope to the current
  directory; deliberate `search` is unaffected and stays fully cross-project.

## [0.14.0] — 2026-08-10

### Changed
- **Injected context is now project-aware.** Retrieval is similarity-only and
  spans every project on the machine, so an excerpt from an unrelated project
  can rank high on a given prompt. The injected header now names the current
  project (from the hook's cwd) and tells the agent to check each excerpt
  against the current task and disregard ones from a different project —
  making the strong model the segmentation layer the embedder can't be. A
  stopgap until real per-project scoping lands (#16 / roadmap); deliberate
  `search` stays fully cross-project.

## [0.13.0] — 2026-08-10

### Changed
- **The injection notice now lists which memories were pulled**, not just a
  count. Each recalled chunk gets a one-line entry — date, agent/role,
  project, and a short snippet — so you can see what rode into a prompt at a
  glance, passively, without the agent stopping to narrate it. Still a
  user-only `systemMessage` (never added to the model's context), still ends
  with the `/history:inject` toggle.

### Fixed
- A trigger test that compared a new file's mtime against the stamp could
  flake on coarse-granularity filesystems; it now forces the mtime
  deterministically.

## [0.12.0] — 2026-08-10

### Changed
- **Context injection is now ON by default.** Retrieval-only recall is
  local, free, and precision-gated, so it earns its place without an opt-in
  step. Disable per-machine with `agent-history inject off` (writes an
  off-marker) or `AGENT_HISTORY_INJECT=0`; `=1` forces it on. Existing
  `inject on` installs are unaffected.

### Added
- **Visible recall count.** The injection hook now emits a `systemMessage`
  — `📚 agent-history: N memories recalled · /history:inject to toggle` — so
  ambient injection is no longer invisible. It is shown to the user only,
  never added to the model's context.
- **`/history:inject` command** and `agent-history inject toggle` — flip
  injection on/off without hand-editing anything. `inject status` shows the
  current state and how to change it.

- **`agent-history purge`** — permanent, surgical deletion, the counterpart
  `reindex --force` never was. Target with `--cwd`, `--session`, `--agent`
  (AND-combined) or `--all` for total destruction; prints the count and
  requires `--yes` to act (previews otherwise). Removes chunks from the
  vector and full-text indexes too. Fills the media-sanitization gap for
  contract-end data destruction. (Dedup caveat: identical text is stored
  once under its first source, so surgical purges match stored attribution;
  `--all` is the only guaranteed-complete wipe.)
- **`agent-history strict` — a compliance profile** for regulated (e.g. CUI)
  work. In strict mode injection defaults **off**, and when explicitly
  enabled retrieves only from the current project (same cwd) — closing the
  cross-project injection path where a chunk from one client could ride into
  a prompt for another. Set via `strict on` or `AGENT_HISTORY_STRICT=1`.
  (Strict mode narrows behaviour; the index remains sensitive-at-rest and
  its storage controls still apply.)

### Fixed
- **Injection can no longer feed itself.** The indexer refuses to index any
  record that begins with this tool's own recall markers (the local hook's
  header or the fleet injectors' `AUTO-RECALLED CONTEXT`), so a persisted
  injection block can never be re-indexed and re-injected into a
  memories-about-memories loop. One choke point in the indexer covers every
  adapter.

## [0.11.0] — 2026-08-10

### Added
- **Recency-aware results.** Relevance ranking now breaks near-ties toward
  the newer chunk (scores compared in rounded buckets — deliberately mild,
  no decay curves to miscalibrate), so a superseded answer only outranks
  its own correction when relevance genuinely separates them. And both the
  CLI (`--sort newest`) and the viewer (a sort dropdown) can order results
  chronologically outright — for "what's the latest on X" rather than
  "what's the best match for X". Pure text-mode results keep exact BM25
  order under relevance sort.

## [0.10.0] — 2026-08-10

### Added
- **`agent-history reembed`** — switch embedding models **without losing
  anything**. The chunk text lives in the index, so a model change never
  needed the source transcripts: every stored chunk is re-embedded with the
  configured model, staged alongside the old vectors (searches keep working
  throughout), and swapped in atomically at the end. Interrupted by a crash
  or an Ollama outage, it resumes where it stopped; a staging run for a
  different model is discarded and restarted. It holds the indexing lock for
  the duration, so a hook firing mid-run cannot insert vectors the swap
  would discard.
- **`reindex` now refuses to destroy orphaned history.** When chunks exist
  whose source files are gone — for a mature index, most of it — a wipe
  discards the only surviving copy. `reindex` counts them, refuses, and
  points at `reembed`; `--force` overrides. It also fails closed when the
  index exists but cannot be opened: an index this Python cannot rebuild is
  one it must not delete.

### Changed
- README rewritten as one coherent document: supported sources up front,
  quickstart, full command reference, and the `index`/`reembed`/`reindex`
  triad replacing the old "reindex is destructive" guidance.

## [0.9.0] — 2026-08-10

### Added
- **Refresh-on-change for docs** — the store's first and only delete path.
  When a re-indexed document no longer contains previously indexed text,
  those chunks are removed from the chunk store, the vector index, and the
  full-text index. Deliberately narrow: only mutable sources (the docs
  adapter marks itself `mutable`) are eligible, only origins actually
  re-read this run are considered, any hash produced by *any* source this
  run survives, and a document deleted from disk keeps its chunks.
  Transcript data is structurally untouchable. Runs even when a pure
  deletion produces no new chunks.
- `agent-history docs add|remove|list` — persist documentation roots in
  the data directory instead of relying on an environment variable, which
  hook processes don't reliably inherit (Windows especially).
  `$AGENT_HISTORY_DOCS_DIRS` still works and is merged in.

## [0.8.0] — 2026-08-10

### Added
- **Docs adapter** — index arbitrary documentation trees (`*.md`,
  `*.markdown`, `*.txt`) alongside transcripts, so one search spans "what
  was said" and "what was written down": runbooks, ops notes, session
  summaries. Entirely opt-in via `AGENT_HISTORY_DOCS_DIRS`
  (os.pathsep-separated roots) — nothing is auto-detected, because guessing
  at documentation locations would mean reading directories the user never
  offered. Trees are walked with vendored/hidden directories pruned
  (`node_modules`, `.git`, dot-directories, build output), files over 2MB
  are skipped as logs rather than documents, and records carry `role="doc"`
  with the file's path as a stable identifier. This closes the gap with
  hand-rolled doc indexers (e.g. a semsearch-style ops corpus) so a single
  agent-history install can replace them.

## [0.7.0] — 2026-08-09

### Added
- **Opt-in context injection** — `agent-history inject on`. A
  UserPromptSubmit hook embeds each prompt locally, retrieves past-session
  chunks about it, and hands them to the agent as additional context — the
  "stop re-explaining the project" feature, with no LLM involved anywhere:
  the prompt is the query and the chunks are injected verbatim.
  Precision-first by design: off by default, an absolute distance cutoff
  (`AGENT_HISTORY_INJECT_MAX_DIST`, default 17.0, calibrated so on-topic
  hits at 14–16 pass and nonsense at ~20 fails), hard caps (3 chunks /
  2,200 chars), the current session's own chunks excluded, trivial and
  slash-command prompts skipped, and nothing injected when Ollama is
  unreachable — a fast silent no-op is always preferred over noisy context.
  Every failure path exits 0 so the hook can never break a prompt.
- **OpenClaw adapter** — JSONL sessions under `~/.openclaw/agents/*/sessions/`
  (format verified against a live 2026.4.26 install), skipping the
  `*.trajectory.jsonl` tool-traffic duplicates and heartbeat noise, plus
  workspace markdown (`SOUL.md`, `MEMORY.md`, the `memory/` tree). Override
  the root with `AGENT_HISTORY_OPENCLAW_DIRS`. This completes the roadmap's
  adapter list — and its immediate job: indexing an OpenClaw install's full
  history *before* a migration to another agent discards it.

## [0.6.0] — 2026-08-09

### Added
- **Three new agents.** Adapters for OpenAI Codex CLI (JSONL rollouts under
  `~/.codex/sessions/`, including the WSL Windows side), OpenCode (SQLite at
  `~/.local/share/opencode/opencode.db`), and Hermes (SQLite at
  `~/.hermes*/state.db`, one per profile). The SQLite adapters open their
  sources read-only and select named columns only — the same databases hold
  OAuth tokens and system prompts, which must never reach the index. Override
  locations with `AGENT_HISTORY_CODEX`, `AGENT_HISTORY_OPENCODE_DB`, and
  `AGENT_HISTORY_HERMES_DIRS`.
- **Hybrid search.** An FTS5 index now sits alongside the vectors, and
  `search` fuses BM25 and vector rankings (reciprocal rank fusion) by
  default. Exact identifiers — error codes, function names — that embed
  poorly now rank properly. `--mode vector` restores the old behaviour;
  `--mode text` needs no Ollama at all, and hybrid degrades to it with a
  note when the embedding endpoint is down. An existing index gains the
  FTS table automatically on its next write.
- `agent-history show <session-or-origin>` — prints the conversation a
  search hit belongs to, read from the index rather than the source
  transcript (which frequently no longer exists). `--around <timestamp>`
  centres the window on the hit.
- `agent-history serve` — a local web viewer over the same search, standard
  library only, bound strictly to 127.0.0.1 with no flag to change it.

### Fixed
- `trigger --if-changed` only stat-ed `*.jsonl` and `*.md` files, so it
  could never notice a change in a database-backed source. File roots (and
  their `-wal` sidecars) are now checked directly.

## [0.5.0] — 2026-08-07

### Added
- **Windows support.** CI now covers Python 3.10–3.13 on Windows alongside
  Linux and macOS, plus PowerShell parsing and PSScriptAnalyzer for the new
  `install.ps1` and `sync-local.ps1`.
- `agent-history trigger` — automatic indexing moved out of bash and into the
  CLI, so detaching, locking, change detection and logging behave identically
  on every platform. The plugin hooks now call it directly, which removes the
  `${CLAUDE_PLUGIN_ROOT}` script path entirely.

### Fixed
- `AGENT_HISTORY_EXTRA_DIRS` split on `:`, which tore `C:\Users\...` in half.
  It now uses the platform separator.
- `reindex` failed on Windows with `WinError 32` because the index file was
  still open. Connections are collected first, and the tables are cleared in
  place if the file is still held.
- Windows now uses `%LOCALAPPDATA%` rather than `~/.local/share`.
- A trigger that finds the lock held now gives up after 5 seconds instead of
  waiting 15 minutes. Nothing is lost — the holder stamps at the start, so the
  next `--if-changed` run picks up anything written since.

### Changed
- The index cannot be made owner-only on Windows; POSIX mode bits do not exist
  there. Documented, with an `icacls` recipe.

## [0.4.4] — 2026-08-06

### Added
- `main` is protected: changes require a pull request with green CI. A
  `ci-success` job aggregates the matrix so protection can require one stable
  check rather than job names that shift with the matrix.
- Merging a version bump to `main` now tags it and publishes a GitHub release
  automatically, using that version's CHANGELOG entry as the notes.

## [0.4.3] — 2026-08-06

### Documentation
- Identified the mechanism behind deleted transcripts: Claude Code's
  `cleanupPeriodDays` setting defaults to 30 days and sweeps session files at
  startup. Verified against real data — not one of 1,616 deleted transcripts had
  a last message younger than 30 days, while surviving files had a median age of
  7 days. The README now cites the setting rather than describing the loss as
  incidental.

### Fixed
- A Python whose `sqlite3` lacks extension support now produces a clear,
  actionable error instead of `AttributeError`, and `doctor` reports it.
  CI found this is real on macOS with uv-managed Python 3.11–3.13 (3.10 works);
  the vector tests skip on such platforms so the rest of the suite still runs.

### Added
- Test suite (67 tests) covering chunking, dedup, transcript parsing, schema and
  model identity, the loopback guard, and WSL profile disambiguation. Runs
  without Ollama — the embedder is stubbed.
- CI across Python 3.10–3.13 on Ubuntu and macOS, plus shell-script syntax
  checks, a guard against bash 4+ builtins, manifest validation, cross-manifest
  version agreement, and a check that no index or log is ever tracked.
- `scripts/sync-local.sh` — reconciles the checkout, the installed CLI, and the
  plugin, which drift independently. `--check` reports without changing
  anything and exits non-zero on drift.
- `agent-history --version`.

## [0.3.0] — 2026-08-06

### Changed
- **Breaking.** The plugin is now named `history` rather than `agent-history`,
  so its command is `/history:search` instead of
  `/agent-history:search-history`. Claude Code namespaces plugin components as
  `<plugin>:<component>` with no opt-out, so the shorter name is the only way to
  a shorter command. Reinstall with `/plugin install history@agent-history`.
- The repository, Python package, and CLI keep the `agent-history` name.

## [0.2.2] — 2026-08-06

### Added
- Architecture documentation: module map, storage schema, and the division of
  labour between Ollama (text → vectors) and sqlite-vec (the actual search).

## [0.2.1] — 2026-08-06

### Fixed
- `trigger-index.sh` used `mapfile`, a bash 4 builtin, so `--if-changed` failed
  on the bash 3.2 that ships with macOS.

### Added
- Documented the real dependency surface, including the `sqlite3`
  extension-loading requirement that some distribution and Conda builds compile
  out, and that the Ollama CLI is not needed — only the HTTP endpoint.

## [0.2.0] — 2026-08-06

### Security
- The index is created `0600` inside a `0700` directory. It previously inherited
  the default umask and was written `0644` in `0755`, readable by every local
  account — while the transcripts it copies are `0600`.
- A non-loopback `OLLAMA_URL` is now refused unless `AGENT_HISTORY_ALLOW_REMOTE=1`
  is set. Indexing sends the full text of every message to that endpoint, so the
  previous behaviour was an unguarded bulk exfiltration channel.
- WSL detection selected every profile under `/mnt/c/Users`, which on a shared
  machine pulled other people's conversations into a private index. A profile is
  now chosen only when exactly one has transcripts.

### Changed
- Documented that the index routinely contains real credentials. An audit of a
  12,819-chunk index built from ordinary use found live database URIs with
  passwords, API keys, and 32 `password=` assignments.

## [0.1.3] — 2026-08-06

### Changed
- `reindex` is documented as destructive. Agents delete old transcripts and keep
  no archive, so the index becomes the only surviving copy — 67% of a mature
  index measured here came from files no longer on disk, and `reindex` discards
  all of it.

## [0.1.2] — 2026-08-06

### Fixed
- `install.sh` printed bash redirect errors when no controlling terminal was
  present (CI, `curl | bash`). It now probes `/dev/tty` by opening it.

## [0.1.1] — 2026-08-06

### Fixed
- Line-buffer stdout. Hooks and cron redirect to a log file, which made Python
  block-buffer; a long index wrote nothing for minutes and read as a hang.

## [0.1.0] — 2026-08-06

### Added
- Initial release: local semantic search over Claude Code transcripts using
  Ollama embeddings and sqlite-vec, as a CLI and a Claude Code plugin.
- Adapter interface so further agents are one module each.
- Embedding dimension probed from the model rather than assumed, with a
  mismatch guard.
- `doctor`, `sources`, and `datadir` subcommands.
