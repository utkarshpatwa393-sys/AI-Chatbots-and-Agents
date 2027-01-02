"""Deterministic offline intent classifier, argument extractor, and clarification detector."""

from __future__ import annotations

import datetime as dt
import re
from typing import Optional

from schemas import ParsedCommand

WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

TIME_RE = re.compile(
    r"\b(?:at\s+)?(\d{1,2})(?::(\d{1,2}))?\s*(a\.m\.?|p\.m\.?|am|pm)?(?=$|\s|[.,;!?])",
    re.IGNORECASE,
)

WORD_HOURS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
WORD_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
WORD_UNITS = {
    "zero": 0, "oh": 0, "o": 0,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}

SPOKEN_TIME_RE = re.compile(
    r"\b(?:at\s+)?("
    + "|".join(WORD_HOURS)
    + r")(?:\s+(?:o'clock|oclock|"
    + r"(?:oh|o)\s+(?:one|two|three|four|five|six|seven|eight|nine)|"
    + r"(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)|"
    + r"(?:twenty|thirty|forty|fifty)(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?"
    + r"))?\s+(a\.m\.?|p\.m\.?|am|pm)(?=$|\s|[.,;!?])",
    re.IGNORECASE,
)

ISO_DATE_RE = re.compile(r"\b(?:on\s+)?(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)

DATE_PHRASE_RE = re.compile(
    r"\b(?:on\s+)?(today|tomorrow|next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"on\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def parse_reference_date(reference_date: Optional[str | dt.date]) -> dt.date:
    """Resolve an optional ISO reference date, defaulting to today."""
    if reference_date is None:
        return dt.date.today()
    if isinstance(reference_date, dt.date):
        return reference_date
    return dt.date.fromisoformat(reference_date.strip())


def extract_date(text: str, ref_date: dt.date) -> tuple[Optional[str], str, Optional[str]]:
    """Extract an ISO-8601 date string and return (date_iso, remaining_text, error_reason)."""
    iso_match = ISO_DATE_RE.search(text)
    if iso_match:
        raw_date = iso_match.group(1)
        cleaned = (text[: iso_match.start()] + " " + text[iso_match.end() :]).strip()
        try:
            dt.date.fromisoformat(raw_date)
        except ValueError:
            return None, cleaned, f"invalid calendar date '{raw_date}'"
        return raw_date, cleaned, None

    lowered = text.lower()
    if re.search(r"\b(?:on\s+)?tomorrow\b", lowered):
        cleaned = re.sub(r"\b(?:on\s+)?tomorrow\b", " ", text, count=1, flags=re.IGNORECASE)
        return (ref_date + dt.timedelta(days=1)).isoformat(), cleaned.strip(), None

    if re.search(r"\b(?:on\s+)?today\b", lowered):
        cleaned = re.sub(r"\b(?:on\s+)?today\b", " ", text, count=1, flags=re.IGNORECASE)
        return ref_date.isoformat(), cleaned.strip(), None

    next_day = re.search(
        r"\b(?:next|on)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        text,
        re.IGNORECASE,
    )
    if next_day:
        target = WEEKDAYS[next_day.group(1).lower()]
        delta = (target - ref_date.weekday()) % 7
        if delta == 0:
            delta = 7
        cleaned = (text[: next_day.start()] + " " + text[next_day.end() :]).strip()
        return (ref_date + dt.timedelta(days=delta)).isoformat(), cleaned, None

    return None, text, None


def _parse_spoken_minute(phrase: str) -> Optional[int]:
    tokens = re.split(r"[\s-]+", phrase.strip().lower())
    if not tokens or tokens[0] in ("o'clock", "oclock"):
        return 0
    if len(tokens) == 2 and tokens[0] in ("oh", "o") and tokens[1] in WORD_UNITS and WORD_UNITS[tokens[1]] <= 9:
        return WORD_UNITS[tokens[1]]
    if len(tokens) == 1 and tokens[0] in WORD_UNITS:
        return WORD_UNITS[tokens[0]]
    if tokens[0] in WORD_TENS:
        base = WORD_TENS[tokens[0]]
        if len(tokens) == 1:
            return base
        if len(tokens) == 2 and tokens[1] in WORD_UNITS and 1 <= WORD_UNITS[tokens[1]] <= 9:
            return base + WORD_UNITS[tokens[1]]
    return None


def extract_time(text: str) -> tuple[Optional[str], str, Optional[str]]:
    """Extract normalized 24h HH:MM time from text and return (time_str, remaining_text, error_reason)."""
    for match in TIME_RE.finditer(text):
        hour = int(match.group(1))
        min_raw = match.group(2)
        meridiem = (match.group(3) or "").lower().replace(".", "")
        if not meridiem and min_raw is None and not match.group(0).lower().startswith("at "):
            # Avoid misreading bare numbers like "buy 2 apples" as a time.
            continue
        cleaned = (text[: match.start()] + " " + text[match.end() :]).strip()
        if min_raw is not None:
            if len(min_raw) != 2:
                return None, cleaned, f"invalid minutes in '{match.group(0).strip()}'"
            minute = int(min_raw)
        else:
            minute = 0
        if minute > 59:
            return None, cleaned, f"invalid minute '{minute}'"
        if meridiem:
            if hour < 1 or hour > 12:
                return None, cleaned, f"invalid 12-hour clock value '{hour} {meridiem.upper()}'"
            if meridiem == "pm" and 1 <= hour <= 11:
                hour += 12
            elif meridiem == "am" and hour == 12:
                hour = 0
        elif hour > 23:
            return None, cleaned, f"invalid 24-hour clock value '{hour}'"
        return f"{hour:02d}:{minute:02d}", cleaned, None

    spoken_match = SPOKEN_TIME_RE.search(text)
    if spoken_match:
        hour_word = spoken_match.group(1).lower()
        meridiem = spoken_match.group(2).lower().replace(".", "")
        full_seg = spoken_match.group(0)
        # Extract any minute words strictly between the hour word and meridiem.
        hour_end_rel = spoken_match.end(1) - spoken_match.start()
        mer_start_rel = spoken_match.start(2) - spoken_match.start()
        mid_phrase = full_seg[hour_end_rel:mer_start_rel].strip()
        minute = 0 if not mid_phrase else _parse_spoken_minute(mid_phrase)
        cleaned = (text[: spoken_match.start()] + " " + text[spoken_match.end() :]).strip()
        if minute is None or minute > 59:
            return None, cleaned, f"unrecognized spoken minutes in '{full_seg.strip()}'"
        hour = WORD_HOURS[hour_word]
        if meridiem == "pm" and 1 <= hour <= 11:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        return f"{hour:02d}:{minute:02d}", cleaned, None

    lowered = text.lower()
    if re.search(r"\b(?:at\s+)?noon\b", lowered):
        cleaned = re.sub(r"\b(?:at\s+)?noon\b", " ", text, count=1, flags=re.IGNORECASE)
        return "12:00", cleaned.strip(), None
    if re.search(r"\b(?:at\s+)?midnight\b", lowered):
        cleaned = re.sub(r"\b(?:at\s+)?midnight\b", " ", text, count=1, flags=re.IGNORECASE)
        return "00:00", cleaned.strip(), None
    return None, text, None


def _clean_phrase(text: str) -> str:
    cleaned = re.sub(r"[\s.,;!?]+$", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""
    return cleaned[0].upper() + cleaned[1:]


def parse_command(
    transcript: str,
    reference_date: Optional[str | dt.date] = None,
) -> ParsedCommand:
    """
    Classify a voice transcript into a structured intent and detect missing slots.
    """
    raw = transcript.strip()
    if not raw:
        return ParsedCommand(
            intent="unsupported",
            raw_text="",
            confidence=0.0,
            needs_clarification=True,
            missing_fields=["command"],
            clarification_prompt="I did not catch any command. Please repeat what you would like to do.",
        )

    normalized = re.sub(r"[.!?;]+$", "", raw).strip()
    ref_date = parse_reference_date(reference_date)
    lower = normalized.lower()

    # 1. Search notes
    search_match = re.match(
        r"^(?:search|find|look\s+up)\s+(?:my\s+)?notes?(?:\s+(?:for|about)\s*(.*))?$",
        lower,
    )
    if search_match:
        query_raw = normalized[search_match.start(1) :] if search_match.group(1) else ""
        query = _clean_phrase(query_raw)
        if not query:
            return ParsedCommand(
                intent="search_notes",
                raw_text=raw,
                confidence=0.88,
                needs_clarification=True,
                missing_fields=["query"],
                clarification_prompt="What keyword or topic should I search your notes for?",
            )
        return ParsedCommand(
            intent="search_notes",
            raw_text=raw,
            confidence=0.95,
            query=query,
        )

    # 2. Add item to list (require explicit 'list' target so unrelated "add X to Y" stays unsupported)
    list_match = re.match(
        r"^add\s+(?P<item>.+?)\s+to\s+(?:(?P<poss>my|the)\s+)?(?:(?P<list_name>.+?)\s+)?list$",
        normalized,
        re.IGNORECASE,
    )
    if list_match:
        item = _clean_phrase(list_match.group("item"))
        raw_list = (list_match.group("list_name") or "").strip()
        list_name = _clean_phrase(raw_list)
        missing: list[str] = []
        if not item or item.lower() in {"an item", "item", "something"}:
            missing.append("item")
            item = ""
        if not list_name or list_name.lower() in {"my", "the", "a"}:
            missing.append("list_name")
            list_name = ""
        if missing:
            return ParsedCommand(
                intent="add_list_item",
                raw_text=raw,
                confidence=0.85,
                needs_clarification=True,
                missing_fields=missing,
                clarification_prompt="Please specify both the item to add and which named list to update.",
                list_name=list_name or None,
                item=item or None,
            )
        return ParsedCommand(
            intent="add_list_item",
            raw_text=raw,
            confidence=0.94,
            list_name=list_name,
            item=item,
        )

    # Bare "add item" or "add to my list" without full slots -> ask clarification
    if re.match(r"^add\s+(?:(?:an?\s+)?item\b.*|to\s+(?:my\s+|the\s+)?list\b)$", lower):
        return ParsedCommand(
            intent="add_list_item",
            raw_text=raw,
            confidence=0.8,
            needs_clarification=True,
            missing_fields=["item", "list_name"],
            clarification_prompt="What item would you like to add, and to which list?",
        )

    # 3. Create note
    named_note_match = re.match(
        r"^(?:create|take|write|make)\s+(?:a\s+)?note\s+(?:titled|called)\s+(.+)$",
        normalized,
        re.IGNORECASE,
    )
    if named_note_match:
        rest_note = named_note_match.group(1).strip()
        split_colon = re.match(r"^([^:]+?)\s*:\s*(.*)$", rest_note)
        split_kw = re.match(r"^(.+?)\s+(?:about|that|saying)\s+(.*)$", rest_note, re.IGNORECASE)
        if split_colon:
            explicit_title = _clean_phrase(split_colon.group(1))
            body = _clean_phrase(split_colon.group(2))
        elif split_kw:
            explicit_title = _clean_phrase(split_kw.group(1))
            body = _clean_phrase(split_kw.group(2))
        else:
            explicit_title = _clean_phrase(rest_note)
            body = ""
        if not explicit_title or not body:
            return ParsedCommand(
                intent="create_note",
                raw_text=raw,
                confidence=0.88,
                needs_clarification=True,
                missing_fields=["content"] if explicit_title else ["title", "content"],
                clarification_prompt="Please provide both a note title and body content.",
                title=explicit_title or None,
            )
        return ParsedCommand(
            intent="create_note",
            raw_text=raw,
            confidence=0.95,
            title=explicit_title,
            content=body,
        )

    note_match = re.match(
        r"^(?:create|take|write|make)\s+(?:a\s+)?note(?::|\s+(?:about|that|saying)\s+|\s+)?(.*)$",
        normalized,
        re.IGNORECASE,
    )
    if note_match and re.search(r"\bnote\b", lower):
        body = _clean_phrase(note_match.group(1) or "")
        if not body:
            return ParsedCommand(
                intent="create_note",
                raw_text=raw,
                confidence=0.86,
                needs_clarification=True,
                missing_fields=["content"],
                clarification_prompt="What would you like me to write in the note?",
            )
        title = body[:40]
        return ParsedCommand(
            intent="create_note",
            raw_text=raw,
            confidence=0.93,
            title=title,
            content=body,
        )

    # 4. Create reminder
    if re.match(r"^(?:remind\s+me|create\s+(?:a\s+)?reminder|set\s+(?:a\s+)?reminder)\b", lower):
        rest = re.sub(
            r"^(?:remind\s+me(?:\s+to)?|create\s+(?:a\s+)?reminder(?:\s+to)?|set\s+(?:a\s+)?reminder(?:\s+to)?)\s*",
            "",
            normalized,
            flags=re.IGNORECASE,
        )
        date_val, without_date, date_err = extract_date(rest, ref_date)
        time_val, without_time, time_err = extract_time(without_date)
        title_clean = re.sub(r"^(?:on|at|for|about|to)$", "", without_time.strip(), flags=re.IGNORECASE)
        title = _clean_phrase(title_clean)
        missing = []
        if not title:
            missing.append("title")
        if not date_val:
            missing.append("date")
        if not time_val:
            missing.append("time")

        if missing or date_err or time_err:
            issues = [err for err in (date_err, time_err) if err]
            if missing:
                issues.append(f"missing {', '.join(missing)}")
            return ParsedCommand(
                intent="create_reminder",
                raw_text=raw,
                confidence=0.86,
                needs_clarification=True,
                missing_fields=missing or (["date"] if date_err else ["time"]),
                clarification_prompt=f"To set your reminder, please provide a valid {' and '.join(issues)}.",
                title=title or None,
                date=date_val,
                time=time_val,
            )

        return ParsedCommand(
            intent="create_reminder",
            raw_text=raw,
            confidence=0.96,
            title=title,
            date=date_val,
            time=time_val,
        )

    # 5. Create calendar event
    if re.match(
        r"^(?:schedule|create\s+(?:a\s+)?(?:calendar\s+)?(?:event|meeting)|book\s+(?:a\s+)?meeting)\b",
        lower,
    ):
        rest = re.sub(
            r"^(?:schedule\s+(?:a\s+|an\s+)?(?:calendar\s+)?(?:event|meeting)?\s*|create\s+(?:a\s+)?(?:calendar\s+)?(?:event|meeting)\s*|book\s+(?:a\s+)?meeting\s*)",
            "",
            normalized,
            flags=re.IGNORECASE,
        )
        date_val, without_date, date_err = extract_date(rest, ref_date)
        time_val, without_time, time_err = extract_time(without_date)
        without_time = re.sub(r"^(?:with|for|about|on|at)\s+", "", without_time, flags=re.IGNORECASE)
        title_clean = re.sub(r"^(?:on|at|for|with|about)$", "", without_time.strip(), flags=re.IGNORECASE)
        title = _clean_phrase(title_clean)

        missing = []
        if not title:
            missing.append("title")
        if not date_val:
            missing.append("date")
        if not time_val:
            missing.append("time")

        if missing or date_err or time_err:
            issues = [err for err in (date_err, time_err) if err]
            if missing:
                issues.append(f"missing {', '.join(missing)}")
            return ParsedCommand(
                intent="create_calendar_event",
                raw_text=raw,
                confidence=0.85,
                needs_clarification=True,
                missing_fields=missing or (["date"] if date_err else ["time"]),
                clarification_prompt=f"To schedule that event, please provide a valid {' and '.join(issues)}.",
                title=title or None,
                date=date_val,
                time=time_val,
            )

        return ParsedCommand(
            intent="create_calendar_event",
            raw_text=raw,
            confidence=0.95,
            title=title,
            date=date_val,
            time=time_val,
            duration_minutes=30,
        )

    # 6. Unsupported fallback
    return ParsedCommand(
        intent="unsupported",
        raw_text=raw,
        confidence=0.9,
        needs_clarification=False,
        reason=(
            "Unsupported command. Supported intents: create_reminder, create_calendar_event, "
            "create_note, add_list_item, and search_notes."
        ),
    )
