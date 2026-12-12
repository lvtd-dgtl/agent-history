"""Which account (config profile) a chunk came from.

Claude Code and Codex both run a second account from a sibling home directory
(~/.claude-org, ~/.codex-boat). The profile is read from the stored origin
path, so it needs no schema column and works for chunks indexed before
profiles were tracked.
"""
from __future__ import annotations

from .adapters import claude_code, codex

# The profile each agent uses when none is chosen. Output tags only the
# others, so a single-account setup reads exactly as before.
DEFAULTS = frozenset({"claude", "codex"})


def profile_of(agent: str | None, origin: str | None) -> str | None:
    """The profile name for a chunk of `agent` stored at `origin`, or None
    for agents without profiles and for roots that do not name one."""
    if agent == claude_code.AGENT:
        return claude_code.profile_of(origin or "")
    if agent == codex.AGENT:
        return codex.profile_of(origin or "")
    return None


def tag(profile: str | None) -> str:
    """"[claude-org]" for a non-default profile, "" otherwise."""
    return f"[{profile}]" if profile and profile not in DEFAULTS else ""
