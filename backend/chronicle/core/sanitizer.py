"""Visual namespace guard & RP-word sanitizer (prevents image generation silhouette drift)."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Descriptors that pollute visual/attire tags (rerouted to status/bio rather than image tags)
VISUAL_DENY_TERMS: tuple[str, ...] = (
    "fertile",
    "fertility",
    "plump",
    "chubby",
    "fat",
    "thick belly",
    "pregnant",
    "pregnancy",
    "womb",
    "fetus",
    "baby bump",
    "conception",
    "breeding",
    "bloated",
    "p-day",
)

_NON_FAT_TERMS = [t for t in sorted(VISUAL_DENY_TERMS, key=len, reverse=True) if t != "fat"]
_DENY_REGEX = re.compile(
    r"(?:\b(?:" + "|".join(re.escape(term) for term in _NON_FAT_TERMS) + r")\b"
    r"|(?<!\bnot\s)(?<!\bnot\stoo\s)(?<!\bnot\svery\s)(?<!\bnot\sreally\s)(?<!\bnever\s)\bfat\b)",
    re.IGNORECASE,
)


@dataclass
class SanitizeResult:
    """Result of sanitizing a visual/attire value."""

    clean_value: str
    rerouted_phrases: list[str]
    blocked_terms: list[str]


def is_visual_namespace(path: str) -> bool:
    """Return True if field path belongs to image-generation visual or attire namespaces."""
    p = path.strip().lower()
    return p.startswith("visual.") or p.startswith("attire.")


def sanitize_visual_text(value: str) -> SanitizeResult:
    """Strip denied terms from visual/attire strings while preserving rerouted phrases."""
    if not isinstance(value, str):
        value = str(value)

    blocked: list[str] = []
    rerouted: list[str] = []
    kept_clauses: list[str] = []

    # Split on commas or semicolons so we preserve non-polluted clauses cleanly
    clauses = re.split(r"([,;])", value)
    i = 0
    while i < len(clauses):
        part = clauses[i]
        sep = clauses[i + 1] if i + 1 < len(clauses) else ""
        i += 2
        if not part.strip():
            continue
        hits = _DENY_REGEX.findall(part)
        if hits:
            blocked.extend([h.lower() for h in hits])
            rerouted.append(part.strip())
            # Also try cleaning inline if the clause contains important safe tokens?
            # Removing only the denied token if other words remain safe:
            stripped = _DENY_REGEX.sub("", part)
            stripped = re.sub(r"\s{2,}", " ", stripped).strip(" -–—,;")
            if stripped and len(stripped) >= 3 and not _DENY_REGEX.search(stripped):
                kept_clauses.append(stripped)
        else:
            kept_clauses.append(part.strip())

    clean = ", ".join(c for c in kept_clauses if c)
    clean = re.sub(r"\s{2,}", " ", clean).strip(" ,;")
    # Deduplicate while preserving order
    unique_blocked = list(dict.fromkeys(blocked))
    unique_rerouted = list(dict.fromkeys(rerouted))
    return SanitizeResult(
        clean_value=clean,
        rerouted_phrases=unique_rerouted,
        blocked_terms=unique_blocked,
    )
