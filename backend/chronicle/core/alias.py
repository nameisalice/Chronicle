"""Multilingual entity alias normalization, title stripping, and fast resolution."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable

from rapidfuzz.distance import DamerauLevenshtein, JaroWinkler

HONORIFICS = frozenset(
    {
        "lady",
        "lord",
        "sir",
        "miss",
        "mrs",
        "ms",
        "mr",
        "madam",
        "madame",
        "dame",
        "doctor",
        "dr",
        "captain",
        "chief",
        "master",
        "mistress",
        "duke",
        "duchess",
        "king",
        "queen",
        "prince",
        "princess",
        "emperor",
        "empress",
        "healer",
        "nurse",
        "professor",
        "elder",
    }
)

_POSSESSIVE_RE = re.compile(r"(?:'s|\u2019s)$")
NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]+")
WHITESPACE_RE = re.compile(r"\s+")

# Common capitalized sentence-starters & pronouns to ignore as unknown name candidates
STOP_CAP_WORDS = frozenset(
    {
        "i",
        "you",
        "he",
        "she",
        "it",
        "we",
        "they",
        "my",
        "your",
        "his",
        "her",
        "our",
        "their",
        "this",
        "that",
        "these",
        "those",
        "here",
        "there",
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "to",
        "and",
        "or",
        "but",
        "however",
        "if",
        "when",
        "while",
        "after",
        "before",
        "during",
        "since",
        "because",
        "then",
        "later",
        "soon",
        "morning",
        "noon",
        "afternoon",
        "evening",
        "night",
        "today",
        "tomorrow",
        "yesterday",
        "hello",
        "welcome",
        "thank",
        "thanks",
        "sorry",
        "please",
        "never",
        "always",
        "yes",
        "no",
        "ooc",
        "time",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "era",
        "user",
        "char",
        "day",
    }
)


def strip_diacritics(text: str) -> str:
    """Normalize unicode to NFKD and remove combining marks."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_name(text: str, strip_honorific: bool = True, strip_possessive: bool = True) -> str:
    """Normalize a character name or alias into a clean comparison key."""
    raw = strip_diacritics(text).lower().strip()
    if strip_possessive:
        raw = _POSSESSIVE_RE.sub("", raw)
    s = NON_ALNUM_SPACE_RE.sub(" ", raw)
    tokens = [t for t in WHITESPACE_RE.split(s) if t]
    if not tokens:
        return ""
    if strip_honorific:
        while len(tokens) > 1 and tokens[0] in HONORIFICS:
            tokens.pop(0)
    return " ".join(tokens)


def phonetic_key(norm: str) -> str:
    """Compute spelling-variant phonetic key (Martha == Marta)."""
    s = normalize_name(norm)
    if not s:
        return ""
    replacements = (
        ("th", "t"),
        ("dh", "d"),
        ("ph", "f"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)
    # Collapse doubled letters (e.g. 'anna' -> 'ana', 'ferren' -> 'feren')
    s = re.sub(r"([a-z])\1+", r"\1", s)
    # Trailing y <-> i
    words = [w[:-1] + "i" if len(w) >= 3 and w.endswith("y") else w for w in s.split()]
    return " ".join(words)


@dataclass
class AliasEntry:
    entity_id: str
    canonical_name: str
    alias_display: str
    norm_key: str
    phon_key: str


@dataclass
class ResolutionMatch:
    entity_id: str
    matched_text: str
    method: str  # exact | phonetic | fuzzy


@dataclass
class ResolutionResult:
    entity_ids: list[str] = field(default_factory=list)
    matches: list[ResolutionMatch] = field(default_factory=list)
    unknown_candidates: list[str] = field(default_factory=list)


class _WordTrie:
    """Lightweight word-boundary multi-pattern matcher (no C extension required)."""

    def __init__(self) -> None:
        self.root: dict[str, dict] = {}
        self.outputs: dict[int, list[str]] = {}

    def add(self, phrase: str, payload: str) -> None:
        words = phrase.split()
        if not words:
            return
        node = self.root
        for w in words:
            node = node.setdefault(w, {})
        node.setdefault("$", []).append(payload)

    def scan_tokens(self, tokens: list[str]) -> list[tuple[str, str]]:
        hits: list[tuple[str, str]] = []
        n = len(tokens)
        for i in range(n):
            node = self.root
            j = i
            while j < n and tokens[j] in node:
                node = node[tokens[j]]
                if "$" in node:
                    phrase = " ".join(tokens[i : j + 1])
                    for payload in node["$"]:
                        hits.append((phrase, payload))
                j += 1
        return hits


class AliasResolver:
    """Resolves entity mentions across titles, possessives, and spelling variants."""

    def __init__(
        self,
        entries: Iterable[tuple[str, str, str]],
        excluded_names: Iterable[str] = (),
    ) -> None:
        """Initialize with (entity_id, canonical_name, alias_display) tuples."""
        self.excluded_norms: set[str] = {
            normalize_name(n) for n in excluded_names if normalize_name(n)
        }
        self.entries: list[AliasEntry] = []
        self.exact_map: dict[str, list[str]] = {}
        self.phon_map: dict[str, list[str]] = {}
        self.canonical_map: dict[str, str] = {}
        self.trie = _WordTrie()

        for eid, canon, alias in entries:
            canon_norm = normalize_name(canon)
            if canon_norm in self.excluded_norms:
                continue
            self.canonical_map[eid] = canon
            for raw_variant in {canon, alias}:
                norm = normalize_name(raw_variant)
                if not norm or norm in self.excluded_norms or len(norm) < 2:
                    continue
                phon = phonetic_key(norm)
                entry = AliasEntry(
                    entity_id=eid,
                    canonical_name=canon,
                    alias_display=raw_variant,
                    norm_key=norm,
                    phon_key=phon,
                )
                self.entries.append(entry)
                self.exact_map.setdefault(norm, [])
                if eid not in self.exact_map[norm]:
                    self.exact_map[norm].append(eid)
                if phon:
                    self.phon_map.setdefault(phon, [])
                    if eid not in self.phon_map[phon]:
                        self.phon_map[phon].append(eid)
                self.trie.add(norm, eid)

        self._known_single_tokens: set[str] = {
            k for k in self.exact_map if " " not in k and len(k) >= 3
        }

    def _disambiguate(
        self,
        candidates: list[str],
        present_ids: set[str],
        recent_ids: list[str],
    ) -> str:
        if len(candidates) == 1:
            return candidates[0]
        for cid in candidates:
            if cid in present_ids:
                return cid
        for rid in recent_ids:
            if rid in candidates:
                return rid
        return candidates[0]

    def resolve_name(
        self,
        name: str,
        present_ids: set[str] | None = None,
        recent_ids: list[str] | None = None,
    ) -> ResolutionMatch | None:
        """Resolve a single name or OOC target string to one entity_id."""
        present = present_ids or set()
        recent = recent_ids or []
        norm = normalize_name(name)
        if not norm or norm in self.excluded_norms:
            return None

        if norm in self.exact_map:
            eid = self._disambiguate(self.exact_map[norm], present, recent)
            return ResolutionMatch(entity_id=eid, matched_text=name, method="exact")

        phon = phonetic_key(norm)
        if phon in self.phon_map:
            eid = self._disambiguate(self.phon_map[phon], present, recent)
            return ResolutionMatch(entity_id=eid, matched_text=name, method="phonetic")

        # Fuzzy match against known normalized keys
        best_score = 0.0
        best_eids: list[str] = []
        for known_key, eids in self.exact_map.items():
            if len(known_key) < 4 or len(norm) < 4:
                continue
            dl_dist = DamerauLevenshtein.distance(norm, known_key)
            if len(known_key) >= 5 and dl_dist <= 1:
                score = 1.0 - (dl_dist * 0.05)
                if score > best_score:
                    best_score = score
                    best_eids = eids
                continue
            jw = JaroWinkler.similarity(norm, known_key)
            if jw >= 0.92 and jw > best_score:
                best_score = jw
                best_eids = eids

        if best_eids:
            eid = self._disambiguate(best_eids, present, recent)
            return ResolutionMatch(entity_id=eid, matched_text=name, method="fuzzy")
        return None

    def scan_text(
        self,
        text: str,
        present_ids: set[str] | None = None,
        recent_ids: list[str] | None = None,
    ) -> ResolutionResult:
        """Scan free-form text and extract all matching entities plus unknown cap words."""
        present = present_ids or set()
        recent = recent_ids or []
        res = ResolutionResult()
        seen: set[str] = set()

        # Tokenize while stripping English possessives and punctuation per token for trie scan
        lowered = re.sub(r"(?:'s|\u2019s)\b", "", strip_diacritics(text).lower())
        raw_clean = NON_ALNUM_SPACE_RE.sub(" ", lowered)
        raw_tokens = [t for t in WHITESPACE_RE.split(raw_clean) if t]
        norm_tokens: list[str] = [tok for tok in raw_tokens if tok not in HONORIFICS]

        # 1. Exact phrase matches via trie
        for phrase, eid in self.trie.scan_tokens(norm_tokens):
            if eid not in seen:
                seen.add(eid)
                res.entity_ids.append(eid)
                res.matches.append(ResolutionMatch(entity_id=eid, matched_text=phrase, method="exact"))

        # 2. Phonetic & fuzzy token check for tokens not already matched
        for tok in norm_tokens:
            if len(tok) < 3:
                continue
            phon = phonetic_key(tok)
            if phon in self.phon_map:
                eid = self._disambiguate(self.phon_map[phon], present, recent)
                if eid not in seen:
                    seen.add(eid)
                    res.entity_ids.append(eid)
                    res.matches.append(ResolutionMatch(entity_id=eid, matched_text=tok, method="phonetic"))
                continue
            if len(tok) >= 5:
                m = self.resolve_name(tok, present_ids=present, recent_ids=recent)
                if m and m.entity_id not in seen:
                    seen.add(m.entity_id)
                    res.entity_ids.append(m.entity_id)
                    res.matches.append(m)

        # 3. Collect unknown capitalized candidate names (heuristic for UI/extractor)
        unknown_seen: set[str] = set()
        for cap in re.findall(r"(?<![.!?]\s)\b([A-Z][a-z]{2,24})\b", text):
            cap_low = cap.lower()
            if cap_low in STOP_CAP_WORDS or cap_low in HONORIFICS or cap_low in self.excluded_norms:
                continue
            if self.resolve_name(cap, present_ids=present, recent_ids=recent) is None:
                if cap not in unknown_seen:
                    unknown_seen.add(cap)
                    res.unknown_candidates.append(cap)

        return res
