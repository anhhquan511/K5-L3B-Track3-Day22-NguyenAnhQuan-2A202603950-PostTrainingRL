"""Bonus S3: Strict JSON verifier for `net_quantity` output."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)\Z", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_json_net_quantity(text: str) -> int | None:
    """Parse a JSON object containing integer field `net_quantity`.

    Rejects duplicate keys (at any nesting level), booleans, floats, strings,
    non-object JSON values, and malformed JSON.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return None
    value = parsed["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Return 1.0 if JSON `net_quantity` strictly matches canonical integer `answer`."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _CANONICAL_INT_RE.match(answer) is None:
        return 0.0
    value = parse_json_net_quantity(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
