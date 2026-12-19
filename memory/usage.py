"""Token/cost usage helpers for the /leaderboard command.

Pure functions (no I/O, no Discord) so they are unit-testable. The DB
writes live in memory/store.py and the network calls in bot.py; this
module only accumulates numbers, parses provider response bodies, and
renders the leaderboard text.
"""


def empty():
    """A fresh zeroed usage accumulator."""
    return {"input_tokens": 0, "output_tokens": 0, "cost": 0.0}


def _int(value):
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _float(value):
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def accumulate(usage, input_tokens=0, output_tokens=0, cost=0.0):
    """Add one call's usage into a mutable dict and return it.

    A single reply can span several calls (vision + chat, or a fallback
    model after a failed primary), so numbers ADD rather than overwrite.
    Never raises; a None accumulator becomes a fresh one.
    """
    if usage is None:
        usage = empty()
    usage["input_tokens"] = _int(usage.get("input_tokens")) + _int(input_tokens)
    usage["output_tokens"] = (_int(usage.get("output_tokens"))
                              + _int(output_tokens))
    usage["cost"] = _float(usage.get("cost")) + _float(cost)
    return usage


def from_openrouter(data):
    """(input_tokens, output_tokens, cost) from an OpenRouter response.

    Reads the `usage` object (prompt_tokens / completion_tokens / cost).
    Missing or malformed fields become 0.
    """
    if not isinstance(data, dict):
        return 0, 0, 0.0
    u = data.get("usage")
    if not isinstance(u, dict):
        return 0, 0, 0.0
    return (_int(u.get("prompt_tokens")), _int(u.get("completion_tokens")),
            _float(u.get("cost")))


def from_ollama(body):
    """(input_tokens, output_tokens, cost) from an Ollama response.

    Local inference is free, so cost is always 0.0.
    """
    if not isinstance(body, dict):
        return 0, 0, 0.0
    return (_int(body.get("prompt_eval_count")),
            _int(body.get("eval_count")), 0.0)


def format_tokens(count):
    """Thousands-separated integer token count."""
    return f"{_int(count):,}"


def format_cost(cost):
    """Human cost string; extra precision for sub-cent amounts."""
    c = _float(cost)
    if c == 0:
        return "$0"
    if c < 0.01:
        return f"${c:.6f}"
    if c < 1:
        return f"${c:.4f}"
    return f"${c:.2f}"


def _label(row):
    # Usernames (account names), not server nicknames/display names.
    name = str(row.get("username") or row.get("display_name") or "")
    name = name.replace("\n", " ").strip()
    if name:
        return name
    uid = str(row.get("user_id") or "?").strip() or "?"
    return f"user {uid}"


def format_leaderboard(rows, totals=None, limit=10,
                       title="Token leaderboard"):
    """Render the leaderboard as markdown (rows already ranked).

    rows: [{user_id, username, input_tokens, output_tokens, cost,
            calls}] best-first. totals: optional aggregate dict for the
    header line. Empty board -> a short "nothing yet" notice. Pure.
    """
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 10
    lines = [f"## {title}"]
    if totals:
        tin = _int(totals.get("input_tokens"))
        tout = _int(totals.get("output_tokens"))
        lines.append(
            f"**All users:** {format_tokens(tin)} in / "
            f"{format_tokens(tout)} out — {format_tokens(tin + tout)} tokens "
            f"— {format_cost(totals.get('cost'))}")
    rows = list(rows or [])[:max(0, limit)]
    if not rows:
        lines.append("")
        lines.append("No usage recorded yet.")
        return "\n".join(lines)
    lines.append("")
    for i, r in enumerate(rows, 1):
        tin = _int(r.get("input_tokens"))
        tout = _int(r.get("output_tokens"))
        lines.append(
            f"{i}. **{_label(r)}** — {format_tokens(tin)} in / "
            f"{format_tokens(tout)} out — {format_tokens(tin + tout)} total "
            f"— {format_cost(r.get('cost'))}")
    lines.append("")
    lines.append("-# Local (Ollama) tokens count toward totals at $0 cost.")
    return "\n".join(lines)
