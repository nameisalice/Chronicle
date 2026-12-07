"""Custom per-chat calendar math and Clock Authority."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

MINUTES_PER_HOUR = 60
MINUTES_PER_DAY = 1440


class MonthSpec(BaseModel):
    """Definition of a single calendar month."""

    name: str
    days: int = Field(ge=1)
    aliases: list[str] = Field(default_factory=list)


class CalendarAnchor(BaseModel):
    """Anchor date tying an in-game date to a weekday and Day N index."""

    year: int = 1
    month: int = 1  # 1-based month index
    day: int = 1    # 1-based day of month
    weekday: str = "Monday"
    day_index: int = 1


class CalendarConfig(BaseModel):
    """Per-chat configurable calendar definition."""

    name: str = "Standard"
    era_suffix: str = ""
    months: list[MonthSpec] = Field(default_factory=list)
    leap_rule: str = Field(default="gregorian", pattern="^(none|gregorian)$")
    weekdays: list[str] = Field(
        default_factory=lambda: [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]
    )
    anchor: CalendarAnchor = Field(default_factory=CalendarAnchor)
    auto_anchored: bool = False

    def model_post_init(self, __context: Any) -> None:
        if not self.months:
            self.months = default_months()

    def is_leap_year(self, year: int) -> bool:
        if self.leap_rule != "gregorian":
            return False
        return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)

    def days_in_month(self, year: int, month: int) -> int:
        spec = self.months[month - 1]
        if self.leap_rule == "gregorian" and month == 2 and self.is_leap_year(year) and len(self.months) == 12:
            return spec.days + 1
        return spec.days

    def days_in_year(self, year: int) -> int:
        return sum(self.days_in_month(year, m) for m in range(1, len(self.months) + 1))

    def month_lookup(self) -> dict[str, int]:
        mapping: dict[str, int] = {}
        for idx, m in enumerate(self.months, start=1):
            mapping[m.name.lower()] = idx
            mapping[m.name[:3].lower()] = idx
            for a in m.aliases:
                mapping[a.lower()] = idx
        return mapping

    def to_day_number(self, year: int, month: int, day: int) -> int:
        """Convert (year, month, day) to 0-based days since year 0, month 1, day 1."""
        if not (1 <= month <= len(self.months)):
            raise ValueError(f"Invalid month {month} for calendar {self.name}")
        max_d = self.days_in_month(year, month)
        if not (1 <= day <= max_d):
            raise ValueError(f"Invalid day {day} for month {month} (max {max_d})")

        total = 0
        if year >= 0:
            for y in range(0, year):
                total += self.days_in_year(y)
        else:
            for y in range(year, 0):
                total -= self.days_in_year(y)

        for m in range(1, month):
            total += self.days_in_month(year, m)
        total += day - 1
        return total

    def to_abs_minutes(self, year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
        """Convert calendar date + time to absolute integer minutes."""
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"Invalid time {hour:02d}:{minute:02d}")
        days = self.to_day_number(year, month, day)
        return days * MINUTES_PER_DAY + hour * MINUTES_PER_HOUR + minute

    def from_abs_minutes(self, abs_min: int) -> dict[str, Any]:
        """Convert absolute integer minutes back to structured calendar fields."""
        days = abs_min // MINUTES_PER_DAY
        rem = abs_min % MINUTES_PER_DAY
        hour = rem // MINUTES_PER_HOUR
        minute = rem % MINUTES_PER_HOUR

        year = 0
        if days >= 0:
            while days >= self.days_in_year(year):
                days -= self.days_in_year(year)
                year += 1
        else:
            while days < 0:
                year -= 1
                days += self.days_in_year(year)

        month = 1
        while month <= len(self.months):
            dim = self.days_in_month(year, month)
            if days < dim:
                break
            days -= dim
            month += 1
        day = days + 1

        anchor_day_num = self.to_day_number(self.anchor.year, self.anchor.month, self.anchor.day)
        cur_day_num = self.to_day_number(year, month, day)
        delta_days = cur_day_num - anchor_day_num
        day_index = self.anchor.day_index + delta_days

        if self.weekdays:
            try:
                anchor_wd_idx = [w.lower() for w in self.weekdays].index(self.anchor.weekday.lower())
            except ValueError:
                anchor_wd_idx = 0
            weekday = self.weekdays[(anchor_wd_idx + delta_days) % len(self.weekdays)]
        else:
            weekday = ""

        month_name = self.months[month - 1].name
        era = f" {self.era_suffix}" if self.era_suffix else ""
        formatted = f"{weekday}, {month_name} {day}, {year}{era} {hour:02d}:{minute:02d} (Day {day_index})"
        iso_ig = f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}"
        return {
            "abs_min": abs_min,
            "year": year,
            "month": month,
            "month_name": month_name,
            "day": day,
            "hour": hour,
            "minute": minute,
            "weekday": weekday,
            "day_index": day_index,
            "iso_ig": iso_ig,
            "formatted": formatted,
        }


def default_months() -> list[MonthSpec]:
    """Return standard 12-month list (Gregorian lengths, usable with custom era)."""
    specs = [
        ("January", 31, ["januari", "jan"]),
        ("February", 28, ["februari", "feb"]),
        ("March", 31, ["maret", "mar"]),
        ("April", 30, ["apr"]),
        ("May", 31, ["mei"]),
        ("June", 30, ["juni", "jun"]),
        ("July", 31, ["juli", "jul"]),
        ("August", 31, ["agustus", "agu", "aug"]),
        ("September", 30, ["sep", "sept"]),
        ("October", 31, ["oktober", "okt", "oct"]),
        ("November", 30, ["nov"]),
        ("December", 31, ["desember", "des", "dec"]),
    ]
    return [MonthSpec(name=n, days=d, aliases=a) for n, d, a in specs]


def default_generic_calendar() -> CalendarConfig:
    """Neutral default calendar for any new chat/card; auto-anchors on the first dated message."""
    return CalendarConfig(
        name="Standard",
        era_suffix="",
        months=default_months(),
        leap_rule="gregorian",
        anchor=CalendarAnchor(year=1, month=1, day=1, weekday="Monday", day_index=1),
        auto_anchored=False,
    )


def default_crown_era_calendar() -> CalendarConfig:
    """Explicit named preset for Crown Era tests/reference (never used as global fallback)."""
    return CalendarConfig(
        name="Crown Era",
        era_suffix="Crown Era",
        months=default_months(),
        leap_rule="none",
        anchor=CalendarAnchor(
            year=742,
            month=10,
            day=14,
            weekday="Thursday",
            day_index=1,
        ),
        auto_anchored=True,
    )


@dataclass
class ParsedHeader:
    """Result of parsing a SillyTavern RPG status header line."""

    raw_header: str
    abs_min: int | None
    reported_weekday: str
    expected_weekday: str
    weekday_drift: bool
    location: str
    weather: str
    hour: int | None
    minute: int | None
    year: int | None
    month: int | None
    day: int | None
    reported_day_index: int | None = None
    era_suffix: str = ""
    raw_month_name: str = ""


_HEADER_BLOCK_RE = re.compile(r"^[^\S\r\n]*\[([^\n\]]{10,350})\]", re.MULTILINE)
_TIME_RE = re.compile(r"(?:Time\s*)?(\d{1,2}):(\d{2})\s*(AM|PM)?", re.IGNORECASE)
_DATE_RE = re.compile(
    r"(?:\bDay\s*(?P<day_idx>\d+)\s*[-–—]\s*[^\w]*)?"
    r"(?:(?P<weekday>[A-Za-z]+)\s*,\s*)?"
    r"(?P<month>[A-Za-z]+)\s+(?P<day>\d{1,2})\s*,\s*(?P<year>-?\d+)",
    re.IGNORECASE,
)
_DATE_DMY_RE = re.compile(
    r"(?:\bDay\s*(?P<day_idx>\d+)\s*[-–—]\s*[^\w]*)?"
    r"(?:(?P<weekday>[A-Za-z]+)\s*,\s*)?"
    r"(?P<day>\d{1,2})\s+(?P<month>[A-Za-z][A-Za-z0-9'_-]*)\s*,?\s*(?P<year>-?\d+)",
    re.IGNORECASE,
)


def parse_clock_time(text: str) -> tuple[int, int] | None:
    """Parse HH:MM [AM|PM] into 24-hour (hour, minute)."""
    m = _TIME_RE.search(text)
    if not m:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2))
    ampm = (m.group(3) or "").upper()
    if ampm == "PM" and hour < 12:
        hour += 12
    elif ampm == "AM" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour, minute


def parse_ig_datetime(text: str, cal: CalendarConfig) -> int | None:
    """Parse 'YYYY-MM-DD HH:MM', 'Month D, YYYY HH:MM', or 'D Month, YYYY HH:MM' into abs_min."""
    text = text.strip()
    m_iso = re.match(r"^(-?\d+)-(\d{1,2})-(\d{1,2})(?:\s+(\d{1,2}):(\d{2}))?$", text)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        h = int(m_iso.group(4) or 0)
        mi = int(m_iso.group(5) or 0)
        try:
            return cal.to_abs_minutes(y, mo, d, h, mi)
        except ValueError:
            return None

    m_named = _DATE_RE.search(text) or _DATE_DMY_RE.search(text)
    if m_named:
        month_name = m_named.group("month").lower()
        month_idx = cal.month_lookup().get(month_name)
        if month_idx is not None:
            day = int(m_named.group("day"))
            year = int(m_named.group("year"))
            tm = parse_clock_time(text) or (0, 0)
            try:
                return cal.to_abs_minutes(year, month_idx, day, tm[0], tm[1])
            except ValueError:
                return None
    return None


def parse_header_datetime(text: str, cal: CalendarConfig) -> ParsedHeader | None:
    """Parse status header '[ 🕰️ Time ... | 🗓️ ... | 📍 ... | 🌥️ ... ]' anywhere near message top."""
    m = None
    for cand in _HEADER_BLOCK_RE.finditer(text[:600]):
        if "|" in cand.group(1):
            m = cand
            break
    if not m:
        return None
    raw = m.group(0).strip()
    inner = m.group(1)

    parts = [p.strip() for p in inner.split("|")]
    time_part = parts[0] if len(parts) >= 1 else ""
    date_part = parts[1] if len(parts) >= 2 else ""
    loc_part = parts[2] if len(parts) >= 3 else ""
    weather_part = parts[3] if len(parts) >= 4 else ""

    # Strip leading emoji/labels cleanly
    loc_clean = re.sub(r"^[^\wA-Za-z0-9]+", "", loc_part).strip()
    weather_clean = re.sub(r"^[^\wA-Za-z0-9]+", "", weather_part).strip()

    tm = parse_clock_time(time_part)
    hour, minute = tm if tm else (None, None)

    reported_wd = ""
    expected_wd = ""
    weekday_drift = False
    year = month = day = abs_min = None
    reported_day_index: int | None = None
    era_suffix = ""
    raw_month_name = ""

    dm = _DATE_RE.search(date_part) or _DATE_DMY_RE.search(date_part)
    if dm:
        if dm.group("day_idx"):
            reported_day_index = int(dm.group("day_idx"))
        reported_wd = (dm.group("weekday") or "").strip()
        raw_month_name = dm.group("month").strip()
        month_word = raw_month_name.lower()
        month_idx = cal.month_lookup().get(month_word)
        day = int(dm.group("day"))
        year = int(dm.group("year"))
        tail_era = re.sub(r"[^\w\s.'-]+", "", date_part[dm.end() :]).strip()
        era_suffix = re.sub(r"\s+", " ", tail_era).strip()
        if month_idx is not None:
            month = month_idx
            h = hour if hour is not None else 0
            mi = minute if minute is not None else 0
            try:
                abs_min = cal.to_abs_minutes(year, month, day, h, mi)
                info = cal.from_abs_minutes(abs_min)
                expected_wd = info["weekday"]
                if reported_wd and expected_wd and reported_wd.lower() != expected_wd.lower():
                    weekday_drift = True
            except ValueError:
                abs_min = None

    if abs_min is None and year is None and not loc_clean:
        return None

    return ParsedHeader(
        raw_header=raw,
        abs_min=abs_min,
        reported_weekday=reported_wd,
        expected_weekday=expected_wd,
        weekday_drift=weekday_drift,
        location=loc_clean,
        weather=weather_clean,
        hour=hour,
        minute=minute,
        year=year,
        month=month,
        day=day,
        reported_day_index=reported_day_index,
        era_suffix=era_suffix,
        raw_month_name=raw_month_name,
    )


def auto_anchor_calendar(
    cal: CalendarConfig, header: ParsedHeader
) -> tuple[CalendarConfig, ParsedHeader]:
    """Anchor an unanchored calendar (standard or custom fantasy) on the first dated header seen."""
    if cal.auto_anchored or header.year is None or header.day is None:
        return cal, header
    if header.month is None and not header.raw_month_name:
        return cal, header

    weekdays = list(cal.weekdays)
    anchor_wd = weekdays[0] if weekdays else "Monday"
    if header.reported_weekday and weekdays:
        wd_low = header.reported_weekday.lower()
        for w in weekdays:
            if w.lower() == wd_low:
                anchor_wd = w
                break

    months = list(cal.months)
    leap_rule = cal.leap_rule
    anchor_month = header.month
    if anchor_month is None and header.raw_month_name:
        months = [MonthSpec(name=header.raw_month_name, days=max(30, header.day))]
        leap_rule = "none"
        anchor_month = 1

    new_era = header.era_suffix or ""
    new_name = new_era if new_era else ("Custom" if header.month is None else cal.name)
    anchored_cal = cal.model_copy(
        update={
            "name": new_name,
            "era_suffix": new_era,
            "months": months,
            "leap_rule": leap_rule,
            "weekdays": weekdays,
            "auto_anchored": True,
            "anchor": CalendarAnchor(
                year=header.year,
                month=anchor_month,
                day=header.day,
                weekday=anchor_wd,
                day_index=header.reported_day_index or 1,
            ),
        }
    )
    re_parsed = parse_header_datetime(header.raw_header, anchored_cal) or header
    return anchored_cal, re_parsed


def adopt_unknown_month(
    cal: CalendarConfig, header: ParsedHeader
) -> tuple[CalendarConfig, ParsedHeader, bool]:
    """Append a newly encountered fantasy month to an already-anchored custom calendar without shifting past dates."""
    if (
        not cal.auto_anchored
        or header.month is not None
        or not header.raw_month_name
        or header.day is None
    ):
        return cal, header, False
    is_custom_cal = cal.leap_rule == "none" or len(cal.months) != 12
    if not is_custom_cal:
        return cal, header, False
    if header.raw_month_name.lower() in cal.month_lookup():
        return cal, header, False

    new_months = [*cal.months, MonthSpec(name=header.raw_month_name, days=max(30, header.day))]
    updated_cal = cal.model_copy(update={"months": new_months})
    re_parsed = parse_header_datetime(header.raw_header, updated_cal) or header
    return updated_cal, re_parsed, True


def compute_p_day(clock_abs_min: int, conception_abs_min: int) -> int:
    """Compute integer pregnancy day (P-Day) from absolute minutes."""
    if clock_abs_min <= conception_abs_min:
        return 0
    return (clock_abs_min - conception_abs_min) // MINUTES_PER_DAY


def compute_cycle_phase(clock_abs_min: int, start_abs_min: int, length_days: int = 28) -> dict[str, Any]:
    """Compute menstrual cycle day (1..length_days) and phase name."""
    length = max(21, min(45, length_days))
    delta_days = (clock_abs_min - start_abs_min) // MINUTES_PER_DAY
    cycle_day = (delta_days % length) + 1
    ov_day = max(10, length - 14)
    if cycle_day <= 5:
        phase = "menstrual"
    elif cycle_day < ov_day - 1:
        phase = "follicular"
    elif cycle_day <= ov_day + 1:
        phase = "ovulation"
    else:
        phase = "luteal"
    return {"day": cycle_day, "length": length, "phase": phase}


_DUE_PLUS_RE = re.compile(
    r"^(?:in\s+|\+\s*)?(\d+)\s*(d|day|days|hari|h|hr|hrs|hour|hours|jam)\b",
    re.IGNORECASE,
)


def parse_due_abs_min(due_str: str, cal: CalendarConfig, clock_abs: int | None) -> int | None:
    """Parse thread due time ('YYYY-MM-DD HH:MM', 'Nov 20, 742', '+3d', '16:00') to abs_min."""
    s = (due_str or "").strip()
    if not s:
        return None
    parsed = parse_ig_datetime(s, cal)
    if parsed is not None:
        return parsed
    m_plus = _DUE_PLUS_RE.match(s)
    if m_plus and clock_abs is not None:
        qty = int(m_plus.group(1))
        unit = m_plus.group(2).lower()
        mult = MINUTES_PER_HOUR if unit.startswith(("h", "j")) else MINUTES_PER_DAY
        return clock_abs + qty * mult
    tm = parse_clock_time(s)
    if tm and clock_abs is not None:
        day_start = (clock_abs // MINUTES_PER_DAY) * MINUTES_PER_DAY
        return day_start + tm[0] * MINUTES_PER_HOUR + tm[1]
    return None
