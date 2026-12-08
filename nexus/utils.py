"""Small, dependency-free helpers shared across the app."""

from __future__ import annotations

from datetime import datetime, timezone


def make_title(text: str, max_len: int = 48) -> str:
    """Turn the first user message into a short, clean conversation title."""
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return "New chat"
    if len(cleaned) <= max_len:
        return cleaned
    if max_len <= 3:
        return cleaned[:max_len]
    return cleaned[: max_len - 3].rstrip() + "..."


def pretty_time(iso_timestamp: str | None) -> str:
    """Format an ISO timestamp for display, tolerating malformed input."""
    if not iso_timestamp:
        return ""
    try:
        dt = datetime.fromisoformat(iso_timestamp)
    except ValueError:
        return iso_timestamp
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone().strftime("%b %d, %H:%M")


def human_bytes(num_bytes: int | float) -> str:
    """Return a compact human-readable file size."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"
