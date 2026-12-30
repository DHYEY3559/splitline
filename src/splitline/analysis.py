"""Framing analysis: prompt, strict validation, extraction fallback and cache.

The LLM is treated as an untrusted copywriter. Every field it returns is checked
against the RSS text before it can reach a page:

* quotes must be verbatim substrings of that outlet's own headline or excerpt;
* source ids must exist in the story;
* panels must come from at least two independent outlets;
* anything else falls back to an extractive, headline-only analysis.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from .llm import LLMClient, LLMError
from .models import Article, parse_dt
from .textutil import STOPWORDS, normalize_space, tokenize

PROMPT_VERSION = "splitline-analysis-v1"
CACHE_VERSION = 1
MAX_CACHE_ENTRIES = 600
PROMPT_EXCERPT_CHARS = 480
PROMPT_TITLE_CHARS = 240

QUOTE_MIN_CHARS = 16
QUOTE_MAX_CHARS = 320
_SMALL_WORDS = {
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "vs", "with",
    "against", "after", "over", "amid",
}
# Words kept between shared keywords so a fallback headline still reads like English.
_CONNECTORS = {
    "of", "for", "in", "on", "to", "and", "as", "at", "with", "from", "by",
    "against", "after", "over", "amid",
}
_WORD_SEQUENCE = re.compile(r"[^\W_]+", re.UNICODE)
_TRANSLATE = str.maketrans(
    {
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


class AnalysisError(ValueError):
    """The model output was unusable or failed a provenance check."""


@dataclass
class AnalysisOutcome:
    analysis: dict[str, Any]
    status: str  # "cached" | "llm" | "fallback" | "extractive"
    detail: str = ""
    cache_key: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    attempts: int = 0


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def framing_articles(articles: list[Article]) -> list[Article]:
    """Outlets with non-syndicated copy; all outlets if fewer than two remain."""
    original = [article for article in articles if not article.wire_copy]
    return original if len(original) >= 2 else list(articles)


def build_messages(articles: list[Article], window_hours: float = 36.0) -> tuple[str, str]:
    framing_ids = {article.source_id for article in framing_articles(articles)}
    max_panels = max(2, min(4, len(framing_ids)))
    system = f"""You are the headline-desk editor for Splitline, a neutral Indian news-comparison site. You receive RSS headlines and short excerpts from several Indian news outlets covering the same event. Describe how their framing differs without taking sides, without adding facts that are not in the supplied text, and without inventing quotes.

Return ONLY a JSON object with exactly this shape:
{{
  "headline": "...",
  "split": "...",
  "shared_facts": [{{"fact": "...", "sources": ["source-id", "source-id"]}}],
  "panels": [{{"source_id": "...", "label": "...", "gist": "...", "quote": "..."}}]
}}

Field rules:
- headline: 4-13 words. A neutral, specific label for the event. Do not copy or lightly edit any outlet's headline. Do not name outlets.
- split: one sentence (15-35 words) naming the main difference in emphasis, priority or tone between the outlets.
- shared_facts: 2-4 points. Each "fact" is one sentence of 8-28 words stating something at least two outlets report or clearly imply. "sources" lists every supporting source_id (at least two, only from the supplied list).
- panels: between 2 and {max_panels} items, each from a different outlet whose "framing" flag is true.
  - label: 2-5 words naming the angle, for example "Institutional scrutiny" or "Welfare focus". Neutral, no judgment.
  - gist: one sentence (10-32 words) on what this outlet foregrounds, downplays or leaves out compared with the others, staying strictly within the supplied text.
  - quote: a verbatim, character-for-character substring of that outlet's own supplied "title" or "excerpt" (12-35 words). Copy it exactly; never paraphrase, splice or add ellipses. Prefer the most framing-revealing phrase.
- If an outlet's wire_copy flag is true, you may note in its gist that it carries syndicated copy.
- Describe framing, not truth: never say an outlet is lying, biased or wrong. No loaded adjectives. No opinions.
- Everything must be supported by the supplied text. Do not use outside knowledge.
- Output the JSON object only. No markdown fences, no commentary."""

    outlets: list[dict[str, Any]] = []
    for article in articles:
        outlets.append(
            {
                "source_id": article.source_id,
                "outlet": article.source_name,
                "title": article.title[:PROMPT_TITLE_CHARS],
                "excerpt": article.excerpt[:PROMPT_EXCERPT_CHARS],
                "published_ist": _ist_label(article.published_at),
                "wire_copy": article.wire_copy,
                "framing": article.source_id in framing_ids,
            }
        )
    user = json.dumps(
        {"window_hours": round(window_hours), "outlet_count": len(outlets), "outlets": outlets},
        ensure_ascii=False,
        indent=1,
    )
    return system, user


def _ist_label(value: str) -> str:
    try:
        dt = parse_dt(value)
    except ValueError:
        return value
    from .models import IST

    return dt.astimezone(IST).strftime("%d %b %Y, %I:%M %p IST")


# ---------------------------------------------------------------------------
# Parsing and quote matching
# ---------------------------------------------------------------------------


def parse_json_object(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply, fences or not."""
    if not isinstance(text, str) or not text.strip():
        raise AnalysisError("empty model reply")
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise AnalysisError("reply did not contain a JSON object")


def _canonical_with_map(text: str) -> tuple[str, list[int]]:
    """Case-preserving, whitespace-collapsed text plus a map back to original indices."""
    chars: list[str] = []
    index: list[int] = []
    pending_space = False
    for position, raw_char in enumerate(text or ""):
        for char in raw_char.translate(_TRANSLATE):
            if char.isspace():
                if chars:
                    pending_space = True
                continue
            if pending_space:
                chars.append(" ")
                index.append(position)
                pending_space = False
            chars.append(char)
            index.append(position)
    return "".join(chars), index


def _clean_quote_candidate(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    quote = normalize_space(value)
    quote = quote.strip(" \"'")
    while quote.endswith("...") or quote.endswith("…"):
        quote = quote[:-3].rstrip() if quote.endswith("...") else quote[:-1].rstrip()
    while quote.startswith("...") or quote.startswith("…"):
        quote = quote[3:].lstrip() if quote.startswith("...") else quote[1:].lstrip()
    return quote.strip(" \"'")


def find_verbatim_quote(candidate: str, source_text: str) -> str | None:
    """Return the exact original slice if candidate is a verbatim substring (case-insensitive)."""
    quote = _clean_quote_candidate(candidate)
    if len(quote) < QUOTE_MIN_CHARS:
        return None
    source_norm, index_map = _canonical_with_map(source_text)
    quote_norm, _ = _canonical_with_map(quote)
    if not quote_norm or len(quote_norm) > len(source_norm):
        return None
    start = source_norm.lower().find(quote_norm.lower())
    if start < 0:
        return None
    end = start + len(quote_norm) - 1
    original = normalize_space(source_text[index_map[start] : index_map[end] + 1])
    return original.strip(" ,;:-")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _text(value: Any, field_name: str, *, min_chars: int, max_chars: int, max_words: int | None = None) -> str:
    if not isinstance(value, str):
        raise AnalysisError(f"{field_name} must be a string")
    text = normalize_space(value).strip(" \"'")
    if not (min_chars <= len(text) <= max_chars):
        raise AnalysisError(f"{field_name} length {len(text)} is outside {min_chars}-{max_chars}")
    if max_words is not None and len(text.split()) > max_words:
        raise AnalysisError(f"{field_name} has more than {max_words} words")
    if "\n" in text or "\r" in text:
        raise AnalysisError(f"{field_name} must be a single line")
    return text


def _normalized_title(text: str) -> str:
    return normalize_space(re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())).strip()


def validate_analysis(
    raw: Any,
    articles: list[Article],
    *,
    model: str = "",
    generated_at: str = "",
) -> dict[str, Any]:
    """Return a clean, provenance-checked analysis or raise AnalysisError."""
    if not isinstance(raw, dict):
        raise AnalysisError("analysis must be a JSON object")
    by_source = {article.source_id: article for article in articles}
    framing_ids = {article.source_id for article in framing_articles(articles)}
    all_ids = set(by_source)

    headline = _text(raw.get("headline"), "headline", min_chars=14, max_chars=120, max_words=14)
    headline_words = headline.split()
    if len(headline_words) < 3:
        raise AnalysisError("headline is too short to identify an event")
    headline_key = _normalized_title(headline)
    for article in articles:
        if headline_key and headline_key == _normalized_title(article.title):
            raise AnalysisError("headline copied an outlet's headline")

    split_line = _text(raw.get("split"), "split", min_chars=20, max_chars=280, max_words=45)

    raw_facts = raw.get("shared_facts")
    if not isinstance(raw_facts, list) or not raw_facts:
        raise AnalysisError("shared_facts must be a non-empty list")
    if len(raw_facts) > 6:
        raise AnalysisError("too many shared_facts")
    facts: list[dict[str, Any]] = []
    seen_facts: set[str] = set()
    for index, item in enumerate(raw_facts):
        if not isinstance(item, dict):
            raise AnalysisError(f"shared_facts[{index}] must be an object")
        fact = _text(item.get("fact"), f"shared_facts[{index}].fact", min_chars=15, max_chars=300, max_words=40)
        sources_raw = item.get("sources")
        if not isinstance(sources_raw, list):
            raise AnalysisError(f"shared_facts[{index}].sources must be a list")
        cited: list[str] = []
        for source_id in sources_raw:
            if not isinstance(source_id, str) or source_id not in all_ids:
                raise AnalysisError(f"shared_facts[{index}] cites unknown source {source_id!r}")
            if source_id not in cited:
                cited.append(source_id)
        if len(cited) < 2:
            raise AnalysisError(f"shared_facts[{index}] needs at least two sources")
        fact_key = fact.lower()
        if fact_key in seen_facts:
            continue
        seen_facts.add(fact_key)
        facts.append({"fact": fact, "sources": cited})
    if len(facts) < 1:
        raise AnalysisError("shared_facts had no unique entries")

    raw_panels = raw.get("panels")
    if not isinstance(raw_panels, list) or len(raw_panels) < 2:
        raise AnalysisError("panels must contain at least two outlets")
    max_panels = max(2, min(4, len(framing_ids)))
    if len(raw_panels) > max_panels:
        raise AnalysisError(f"panels must contain at most {max_panels} outlets")
    panels: list[dict[str, str]] = []
    seen_sources: set[str] = set()
    for index, item in enumerate(raw_panels):
        if not isinstance(item, dict):
            raise AnalysisError(f"panels[{index}] must be an object")
        source_id = item.get("source_id")
        if not isinstance(source_id, str) or source_id not in by_source:
            raise AnalysisError(f"panels[{index}] has unknown source_id {source_id!r}")
        if source_id not in framing_ids:
            raise AnalysisError(f"panels[{index}] picked an outlet that only carries wire copy")
        if source_id in seen_sources:
            raise AnalysisError(f"panels[{index}] repeats source {source_id!r}")
        seen_sources.add(source_id)
        article = by_source[source_id]
        label = _text(item.get("label"), f"panels[{index}].label", min_chars=5, max_chars=56, max_words=6)
        gist = _text(item.get("gist"), f"panels[{index}].gist", min_chars=20, max_chars=300, max_words=42)
        quote_candidate = item.get("quote")
        if not isinstance(quote_candidate, str):
            raise AnalysisError(f"panels[{index}].quote must be a string")
        quote = find_verbatim_quote(quote_candidate, article.title)
        quote_from = "headline"
        if quote is None:
            quote = find_verbatim_quote(quote_candidate, article.excerpt)
            quote_from = "excerpt"
        if quote is None:
            raise AnalysisError(
                f"panels[{index}].quote is not a verbatim substring of {source_id}'s headline or excerpt"
            )
        if len(quote) > QUOTE_MAX_CHARS:
            raise AnalysisError(f"panels[{index}].quote is too long")
        panels.append(
            {
                "source_id": source_id,
                "label": label,
                "gist": gist,
                "quote": quote,
                "quote_from": quote_from,
            }
        )
    if len(panels) < 2:
        raise AnalysisError("panels must cover at least two outlets")

    return {
        "headline": headline,
        "split": split_line,
        "shared_facts": facts,
        "panels": panels,
        "method": "llm",
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "generated_at": generated_at,
    }


# ---------------------------------------------------------------------------
# Extractive fallback (no AI involved)
# ---------------------------------------------------------------------------


def _stem(token: str) -> str:
    """Crude plural folding so 'loan' and 'loans' count as the same keyword."""
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _title_case(tokens: list[str], acronyms: set[str] | None = None) -> str:
    acronyms = acronyms or set()
    words: list[str] = []
    for index, token in enumerate(tokens):
        if token in acronyms:
            words.append(token.upper())
        elif index > 0 and token in _SMALL_WORDS:
            words.append(token)
        elif token.isdigit():
            words.append(token)
        else:
            words.append(token[:1].upper() + token[1:])
    return " ".join(words)


def extractive_headline(articles: list[Article], max_words: int = 9) -> str:
    """Build a neutral label from words that at least two headlines share.

    Pick the headline that shares the most keywords with the others, keep only
    those shared keywords in their original order, and retain a connector
    ("for", "against", "after"...) when it sits between two kept words. That
    reads far more naturally than ranking words by frequency alone.
    """
    cased_sequences: list[list[tuple[str, str]]] = []
    for article in articles:
        pairs = [(match.group(0).lower(), match.group(0)) for match in _WORD_SEQUENCE.finditer(article.title or "")]
        cased_sequences.append(pairs)
    acronyms = {
        lower
        for pairs in cased_sequences
        for lower, original in pairs
        if len(original) >= 2 and original.isupper() and any(char.isalpha() for char in original)
    }

    token_lists: list[list[str]] = []
    token_stems: list[list[str]] = []
    for pairs in cased_sequences:
        tokens = [
            lower
            for lower, original in pairs
            if (len(lower) >= 3 or lower in acronyms)
            and lower not in STOPWORDS
            and (not lower.isdigit() or (len(lower) == 4 and original == lower))
        ]
        token_lists.append(tokens)
        token_stems.append([_stem(token) for token in tokens])

    if not any(token_lists):
        return "A story covered by multiple outlets"

    doc_freq: Counter[str] = Counter()
    total_freq: Counter[str] = Counter()
    first_seen: dict[str, tuple[int, int]] = {}
    for doc_index, stems in enumerate(token_stems):
        if not stems:
            continue
        doc_freq.update(set(stems))
        total_freq.update(stems)
        for token_index, stem in enumerate(stems):
            first_seen.setdefault(stem, (doc_index, token_index))

    common = {stem for stem, count in doc_freq.items() if count >= 2}
    if len(common) < 2:
        common = {stem for stem, count in total_freq.items() if count >= 2}
    if not common:
        common = set(total_freq)

    # Base headline: the one sharing the most keywords, then the tightest one.
    def shared_count(index: int) -> int:
        return len({_stem(token) for token in token_lists[index] if _stem(token) in common})

    base_index = max(
        range(len(cased_sequences)),
        key=lambda index: (shared_count(index), -len(cased_sequences[index]), -index),
    )
    base_tokens = [lower for lower, _ in cased_sequences[base_index]]
    base_stems = [_stem(token) for token in base_tokens]
    def keep(token: str, stem: str) -> bool:
        if stem not in common or token in STOPWORDS:
            return False
        if token.isdigit():
            return len(token) == 4  # keep years, drop counts and prices
        return len(token) >= 3 or token in acronyms

    kept_positions = [
        index for index, token in enumerate(base_tokens) if keep(token, base_stems[index])
    ]

    if len(kept_positions) > max_words:
        chosen_positions = sorted(
            sorted(
                kept_positions,
                key=lambda index: (-doc_freq[base_stems[index]], -total_freq[base_stems[index]], index),
            )[:max_words]
        )
    else:
        chosen_positions = kept_positions

    words: list[str] = []
    seen_stems: set[str] = set()
    previous = -1
    for position in chosen_positions:
        stem = base_stems[position]
        if stem in seen_stems:
            continue
        if previous >= 0:
            between = base_tokens[previous + 1 : position]
            if len(between) == 1 and between[0] in _CONNECTORS:
                words.append(between[0])
        words.append(base_tokens[position])
        seen_stems.add(stem)
        previous = position

    content_count = sum(1 for word in words if word not in _CONNECTORS)
    if content_count < 2:
        ranked_stems = sorted(
            common, key=lambda stem: (-doc_freq[stem], -total_freq[stem], first_seen[stem])
        )
        ranked: list[str] = []
        for stem in ranked_stems:
            # Recover a readable surface form from the first headline that has this stem.
            surface = next(
                (token for tokens in token_lists for token in tokens if _stem(token) == stem),
                None,
            )
            if surface and surface not in ranked:
                ranked.append(surface)
            if len(ranked) >= max_words:
                break
        if not ranked:
            return "A story covered by multiple outlets"
        return _title_case(ranked, acronyms)
    return _title_case(words, acronyms)


def extractive_analysis(articles: list[Article], *, generated_at: str = "") -> dict[str, Any]:
    outlet_count = len({article.source_id for article in articles})
    return {
        "headline": extractive_headline(articles),
        "split": (
            f"{outlet_count} outlets are covering this story. "
            "Their original headlines are side by side below."
        ),
        "shared_facts": [],
        "panels": [],
        "method": "extractive",
        "model": "",
        "prompt_version": PROMPT_VERSION,
        "generated_at": generated_at,
    }


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def cache_key(articles: list[Article], model: str, prompt_version: str = PROMPT_VERSION) -> str:
    """Hash of the exact outlet set + model + prompt version.

    If a new outlet joins the cluster the key changes and the story is analysed
    again; re-runs with the same source set are free.
    """
    parts = sorted((article.source_id, article.url) for article in articles)
    raw = json.dumps([prompt_version, model, parts], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def load_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"version": CACHE_VERSION, "entries": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"version": CACHE_VERSION, "entries": {}}
    if not isinstance(raw, dict) or not isinstance(raw.get("entries"), dict):
        return {"version": CACHE_VERSION, "entries": {}}
    return {"version": CACHE_VERSION, "entries": raw["entries"]}


def save_cache(
    path: Path,
    cache: dict[str, Any],
    *,
    now: datetime,
    retention_days: int,
    max_entries: int = MAX_CACHE_ENTRIES,
) -> dict[str, Any]:
    cutoff = now - timedelta(days=retention_days)
    kept: list[tuple[datetime, str, dict[str, Any]]] = []
    for key, entry in (cache.get("entries") or {}).items():
        if not isinstance(entry, dict):
            continue
        try:
            created = parse_dt(str(entry["created_at"]))
            analysis = entry["analysis"]
        except (KeyError, TypeError, ValueError):
            continue
        if created < cutoff or not isinstance(analysis, dict):
            continue
        kept.append((created, key, {"created_at": entry["created_at"], "analysis": analysis}))
    kept.sort(key=lambda item: item[0], reverse=True)
    entries = {key: entry for _, key, entry in kept[:max_entries]}
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": CACHE_VERSION, "entries": entries}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def india_date(value: datetime):
    from .models import IST

    return value.astimezone(IST).date()


def llm_calls_on_day(cache: dict[str, Any], now: datetime) -> int:
    """Count successful LLM analyses already cached for the current IST day."""
    today = india_date(now)
    count = 0
    for entry in (cache.get("entries") or {}).values():
        try:
            created = parse_dt(str(entry["created_at"]))
        except (KeyError, TypeError, ValueError):
            continue
        if india_date(created) == today:
            count += 1
    return count


# ---------------------------------------------------------------------------
# Orchestration for one story
# ---------------------------------------------------------------------------


def analyze_articles(
    articles: list[Article],
    *,
    llm: LLMClient | None,
    cache: dict[str, Any],
    allow_call: bool,
    window_hours: float,
    now: datetime,
    model: str | None = None,
    log: Callable[[str], None] | None = None,
) -> AnalysisOutcome:
    """Return a validated analysis from cache, a fresh LLM call, or fallback."""
    from .models import iso_utc

    now_iso = iso_utc(now)
    model_name = model if model is not None else (llm.config.model if llm is not None else "")
    key = cache_key(articles, model_name)
    entries = cache.setdefault("entries", {})
    cached = entries.get(key)
    if isinstance(cached, dict) and isinstance(cached.get("analysis"), dict):
        return AnalysisOutcome(analysis=dict(cached["analysis"]), status="cached", cache_key=key)

    fallback = extractive_analysis(articles, generated_at=now_iso)
    if not allow_call or llm is None:
        return AnalysisOutcome(analysis=fallback, status="extractive", cache_key=key)

    usage: dict[str, Any] = {}
    attempts = 0
    try:
        system_prompt, user_prompt = build_messages(articles, window_hours)
        response = llm.complete(system_prompt, user_prompt)
        usage = response.usage
        attempts = response.attempts
        raw = parse_json_object(response.content)
        analysis = validate_analysis(
            raw,
            articles,
            model=response.model or model_name,
            generated_at=now_iso,
        )
    except (LLMError, AnalysisError) as exc:
        detail = str(exc)[:320]
        if log:
            log(f"    LLM analysis failed, using extractive fallback: {detail}")
        return AnalysisOutcome(
            analysis=fallback,
            status="fallback",
            detail=detail,
            cache_key=key,
            usage=usage,
            attempts=attempts,
        )
    except Exception as exc:  # noqa: BLE001 - one bad story must never stop the edition
        detail = f"{type(exc).__name__}: {exc}"[:320]
        if log:
            log(f"    unexpected LLM failure, using extractive fallback: {detail}")
        return AnalysisOutcome(
            analysis=fallback,
            status="fallback",
            detail=detail,
            cache_key=key,
            usage=usage,
            attempts=attempts,
        )

    entries[key] = {"created_at": now_iso, "analysis": analysis}
    return AnalysisOutcome(
        analysis=analysis,
        status="llm",
        cache_key=key,
        usage=usage,
        attempts=attempts,
    )
