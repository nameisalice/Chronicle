"""GFX Harvester (K18): strip UI/state HTML blocks and harvest deterministic metadata."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

from typing import Any

from rapidfuzz import fuzz

from chronicle.core.calendar import _HEADER_BLOCK_RE, CalendarConfig, ParsedHeader, parse_header_datetime
from chronicle.core.sanitizer import sanitize_visual_text

_GFX_WRAPPER_RE = re.compile(
    r"<!--\s*GFX_START\s*-->.*?<!--\s*GFX_END\s*-->",
    re.DOTALL | re.IGNORECASE,
)
_INTERNAL_STATES_RE = re.compile(
    r"<internal_states>.*?</internal_states>",
    re.DOTALL | re.IGNORECASE,
)
_DETAILS_OPEN_RE = re.compile(
    r"<details[^>]*>\s*<summary>(.*?)</summary>",
    re.DOTALL | re.IGNORECASE,
)
_DETAILS_CLOSE_RE = re.compile(r"</details>", re.IGNORECASE)
_FONT_TAG_RE = re.compile(r"</?font[^>]*>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_OOC_UTILITY_RE = re.compile(
    r"\[OOC:\s*(?:GENERATE\s+IMAGE|GEN\s+IMG|IMAGE|IMG|RECAP)\b[^\]]*\]",
    re.IGNORECASE,
)
_OOC_BLOCK_RE = re.compile(r"\[OOC:\s*([^\]]+)\]", re.IGNORECASE | re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^\)]+\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_-]*[ \t]*\r?\n)?([\s\S]*?)```")
_PROMPT_LINE_RE = re.compile(
    r"^\s*(?:image\s*prompt|prompt|negative\s*prompt|recap|ringkasan)\s*:.*$",
    re.IGNORECASE | re.MULTILINE,
)
_IMAGE_PROMPT_SIGNAL_RE = re.compile(
    r"\b(?:masterpiece|best\s+quality|very\s+aesthetic|absurdres|score_9|ultra[- ]detailed|photorealistic|1girl|1boy)\b",
    re.IGNORECASE,
)
_PROMPT_QUALITY_NOISE_RE = re.compile(
    r"^(?:masterpiece|best\s+quality|very\s+aesthetic|aesthetic|absurdres|highres|score_\d+(?:_up)?|"
    r"ultra[- ]detailed|highly\s+detailed|photorealistic|realistic|hyperrealistic|8k|4k|uhd|hdr|"
    r"skin\s+texture|highly\s+detailed\s+skin\s+texture|detailed\s+skin|film\s+grain|"
    r"cinematic(?:\s+lighting)?|depth\s+of\s+field|bokeh|sharp\s+focus|portrait|close[- ]up|"
    r"full\s+body|upper\s+body|cowboy\s+shot|looking\s+at\s+viewer|solo|\d+(?:girl|girls|boy|boys)|"
    r"woman|man|mature\s+woman|young\s+woman|mature\s+man|young\s+man|female|male|girl|boy)$",
    re.IGNORECASE,
)
_PROMPT_SCENE_TAG_RE = re.compile(
    r"\b(?:indoors|outdoors|interior|exterior|sunlight|morning\s+light|morning\s+sunlight|"
    r"evening\s+light|moonlight|candlelight|lighting|shadows|window|room|suite|floor|"
    r"kitchen|alley|street|corridor|foyer|tavern|timber|wooden|background|bed|chair|table|wall|door)\b",
    re.IGNORECASE,
)
_PROMPT_ATTIRE_TAG_RE = re.compile(
    r"\b(?:cardigan|blouse|shirt|skirt|dress|pants|trousers|coat|jacket|robe|tunic|"
    r"apron|scarf|boots|shoes|hat|cloak|camisole|corset|gown|vest|jeans|wearing|"
    r"outfit|attire|sleeve|sleeves|stockings|lingerie|bodice|shawl)\b",
    re.IGNORECASE,
)
_PROMPT_MALE_RE = re.compile(r"\b(?:1boy|male|young\s+man|mature\s+man|man)\b", re.IGNORECASE)
_PROMPT_FEMALE_RE = re.compile(
    r"\b(?:1girl|female|young\s+woman|mature\s+woman|woman|girl)\b", re.IGNORECASE
)


@dataclass
class HarvestResult:
    """Structured metadata harvested deterministically from a message."""

    cleaned_text: str
    header: ParsedHeader | None = None
    npc_locations: dict[str, str] = field(default_factory=dict)
    restricted_notes: list[str] = field(default_factory=list)
    tracker_notes: list[str] = field(default_factory=list)
    quests: list[str] = field(default_factory=list)
    chekhov: list[str] = field(default_factory=list)
    factions: list[str] = field(default_factory=list)
    thoughts: list[str] = field(default_factory=list)


def strip_gfx(text: str) -> str:
    """Remove GFX/internal_states wrappers and font tags, preserving pure narrative."""
    cleaned = _GFX_WRAPPER_RE.sub("", text)
    cleaned = _INTERNAL_STATES_RE.sub("", cleaned)
    # Remove stray trailing unclosed <details> blocks if any
    cleaned = re.sub(r"<details>\s*<summary>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = _FONT_TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _clean_section_lines(raw_body: str) -> list[str]:
    """Convert HTML-ish <details> inner body into clean plain text lines."""
    text = re.sub(r"<br\s*/?>", "\n", raw_body, flags=re.IGNORECASE)
    text = _HTML_TAG_RE.sub("", text)
    text = html.unescape(text)
    lines: list[str] = []
    for line in text.splitlines():
        s = re.sub(r"\s+", " ", line).strip()
        if s:
            lines.append(s)
    return lines


def _parse_npc_locations(lines: list[str]) -> dict[str, str]:
    """Parse lines like 'Clara: Academy. Marcus: Ivory Tower.' or 'A, B: Lab.'."""
    result: dict[str, str] = {}
    joined = " ".join(lines)
    # Split clauses where a name: location ends before another Name:
    # Handle period-separated clauses on the same line too.
    segments = re.split(r"(?<=\.)\s+|\n+", "\n".join(lines))
    for seg in segments:
        seg = seg.strip().rstrip(".")
        if ":" not in seg:
            continue
        names_part, loc_part = seg.split(":", 1)
        loc = loc_part.strip()
        if not loc or len(loc) > 120:
            continue
        # Split comma/and-separated entity lists (e.g., "Elena, Marcus, and Clara")
        raw_names = re.split(r",|\band\b|&", names_part, flags=re.IGNORECASE)
        for rn in raw_names:
            name = rn.strip(" -•*")
            if name and 1 <= len(name) <= 50:
                result[name] = loc
    return result


def harvest_message(text: str, cal: CalendarConfig | None = None) -> HarvestResult:
    """Extract header datetime/location and <internal_states> sections from an AI message."""
    cal_cfg = cal or CalendarConfig()
    header = parse_header_datetime(text, cal_cfg)
    cleaned = strip_gfx(text)

    res = HarvestResult(cleaned_text=cleaned, header=header)

    # Extract only from internal_states or GFX region if present
    blocks = _GFX_WRAPPER_RE.findall(text) or _INTERNAL_STATES_RE.findall(text)
    if not blocks:
        return res

    combined_block = "\n".join(blocks)
    opens = list(_DETAILS_OPEN_RE.finditer(combined_block))
    for i, m in enumerate(opens):
        title = _HTML_TAG_RE.sub("", m.group(1)).strip().upper()
        if "INTERNAL STATES" in title:
            # Outer wrapper; inner <details> entries are yielded separately in opens
            continue
        start = m.end()
        next_open = opens[i + 1].start() if i + 1 < len(opens) else len(combined_block)
        close_m = _DETAILS_CLOSE_RE.search(combined_block, start, next_open)
        end = close_m.start() if close_m else next_open
        _consume_section(res, title, combined_block[start:end])

    return res


def _consume_section(res: HarvestResult, raw_title: str, raw_body: str) -> None:
    title = _HTML_TAG_RE.sub("", raw_title).strip().upper()
    lines = _clean_section_lines(raw_body)
    if not lines:
        return

    if "NPC LOCATIONS" in title or "LOCATIONS" in title:
        res.npc_locations.update(_parse_npc_locations(lines))
    elif "GM'S NOTEBOOK" in title or "GM NOTEBOOK" in title or "HIDDEN TRUTHS" in title:
        for line in lines:
            clean_line = re.sub(r"^[-•*]\s*", "", line).strip()
            if clean_line.upper().startswith("[R]"):
                res.restricted_notes.append(clean_line[3:].strip())
            elif clean_line.upper().startswith("[T]"):
                res.tracker_notes.append(clean_line[3:].strip())
            else:
                res.tracker_notes.append(clean_line)
    elif "QUESTS" in title:
        res.quests.extend(lines)
    elif "CHEKHOV" in title:
        res.chekhov.extend(lines)
    elif "FACTIONS" in title:
        res.factions.extend(lines)
    elif "INTERNAL THOUGHTS" in title:
        res.thoughts.extend(lines)


def _matches_quote_text(norm_q: str, hay: str) -> bool:
    h = re.sub(r"\s+", " ", hay).strip().lower()
    return bool(h) and (norm_q in h or fuzz.partial_ratio(norm_q, h) >= 85.0)


def _is_image_prompt_body(body: str) -> bool:
    return body.count(",") >= 4 and len(_IMAGE_PROMPT_SIGNAL_RE.findall(body)) >= 2


def extract_image_prompt_blocks(text: str) -> list[str]:
    """Extract fenced image-generation prompt blocks (e.g., 'masterpiece, ...') from message text."""
    if not text:
        return []
    blocks: list[str] = []
    for m in _FENCED_BLOCK_RE.finditer(text):
        body = (m.group(1) or "").strip()
        if _is_image_prompt_body(body):
            blocks.append(body)
    return blocks


def strip_image_prompt_blocks(text: str) -> str:
    """Remove fenced image-generation prompt blocks while preserving unrelated code blocks."""
    if not text:
        return ""
    return _FENCED_BLOCK_RE.sub(
        lambda m: "" if _is_image_prompt_body((m.group(1) or "").strip()) else m.group(0),
        text,
    )


def strip_utility_ooc_and_images(text: str) -> str:
    """Remove utility OOC tags (GENERATE IMAGE / RECAP), image tags, and image-prompt blocks."""
    cleaned = _OOC_UTILITY_RE.sub("", text or "")
    cleaned = strip_image_prompt_blocks(cleaned)
    cleaned = _MD_IMAGE_RE.sub("", cleaned)
    cleaned = _HTML_IMG_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def is_utility_ooc_only(text: str) -> bool:
    """Return True when message consists solely of utility OOC directives/images and no RP text."""
    if not text or not _OOC_UTILITY_RE.search(text):
        return False
    rem = strip_utility_ooc_and_images(text)
    rem = re.sub(r"[\s\W_]+", "", rem, flags=re.UNICODE)
    return len(rem) < 3


def is_ooc_utility_reply(text: str, cal: CalendarConfig | None = None) -> bool:
    """Return True when an AI reply after utility OOC is only image/prompt/recap rather than RP prose."""
    if not text:
        return True
    has_prompt_block = bool(extract_image_prompt_blocks(text))
    if not has_prompt_block and harvest_message(text, cal).header is not None:
        return False
    has_img = bool(_MD_IMAGE_RE.search(text) or _HTML_IMG_RE.search(text) or has_prompt_block)
    cleaned = strip_gfx(text)
    if has_prompt_block:
        cleaned = _HEADER_BLOCK_RE.sub("", cleaned)
    cleaned = strip_utility_ooc_and_images(cleaned)
    cleaned = _FENCED_BLOCK_RE.sub("", cleaned)
    cleaned = _OOC_BLOCK_RE.sub("", cleaned)
    cleaned = _PROMPT_LINE_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return len(cleaned) < (120 if has_prompt_block else (220 if has_img else 120))


def parse_character_visual_from_prompt(
    prompt_text: str,
    resolver: Any,
    *,
    char_entity_ids: set[str] | None = None,
) -> dict[str, Any] | None:
    """Extract gender, permanent physical traits, and default attire for a single named character."""
    if not prompt_text or not resolver:
        return None
    scan = resolver.scan_text(prompt_text)
    matched = [
        eid
        for eid in scan.entity_ids
        if char_entity_ids is None or eid in char_entity_ids
    ]
    if len(matched) != 1:
        return None
    target_eid = matched[0]

    has_female = bool(_PROMPT_FEMALE_RE.search(prompt_text))
    has_male = bool(_PROMPT_MALE_RE.search(prompt_text))
    gender = ""
    if has_male and not re.search(r"\b1girl\b", prompt_text, re.IGNORECASE):
        gender = "male" if (not has_female or re.search(r"\b1boy\b", prompt_text, re.IGNORECASE)) else "female"
    elif has_female:
        gender = "female"

    phys_tags: list[str] = []
    attire_tags: list[str] = []
    for raw_tag in prompt_text.split(","):
        tag = re.sub(r"\s+", " ", raw_tag).strip()
        if not tag:
            continue
        if _PROMPT_QUALITY_NOISE_RE.match(tag):
            continue
        resolved = resolver.resolve_name(tag)
        if resolved and resolved.entity_id == target_eid:
            continue
        if _PROMPT_SCENE_TAG_RE.search(tag):
            continue
        if _PROMPT_ATTIRE_TAG_RE.search(tag):
            attire_tags.append(tag)
            continue
        san = sanitize_visual_text(tag)
        if san.clean_value:
            phys_tags.append(san.clean_value)

    if len(phys_tags) < 2:
        return None
    return {
        "entity_id": target_eid,
        "gender": gender,
        "visual_summary": ", ".join(phys_tags),
        "attire_default": ", ".join(attire_tags),
        "quote": re.sub(r"\s+", " ", prompt_text).strip()[:160],
    }


def quote_is_inside_ooc(quote: str, source_text: str) -> bool:
    """Return True when quote is grounded inside an [OOC: ...] block and not in regular RP narration."""
    if not source_text:
        return False
    blocks = list(_OOC_BLOCK_RE.finditer(source_text))
    if not blocks:
        return False
    norm_q = re.sub(r"\s+", " ", quote or "").strip().lower()
    if len(norm_q) < 4:
        return False
    outside = _OOC_BLOCK_RE.sub(" ", source_text)
    if _matches_quote_text(norm_q, outside):
        return False
    return any(
        _matches_quote_text(norm_q, m.group(0)) or _matches_quote_text(norm_q, m.group(1))
        for m in blocks
    )
