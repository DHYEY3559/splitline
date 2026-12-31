"""Framing analysis: deterministic comparison lines from RSS text.

No LLM, no API key, no network at build time. Every line is grounded in the
outlets' own RSS headlines and excerpts:

* quotes are verbatim substrings of that outlet's own headline or excerpt;
* source ids must exist in the story;
* panels come from independent outlets only;
* split lines use internal framing angles (community, legal, policy, ...)
  that are never shown to readers as political labels.

The output is pure Python string processing, so it runs on any host with
200-300 MB of RAM and needs no model file, API key or GPU.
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

from .models import Article, parse_dt
from .textutil import STOPWORDS, normalize_space, tokenize, proper_nouns

ANALYSIS_VERSION = "splitline-deterministic-v1"
CACHE_VERSION = 1
MAX_CACHE_ENTRIES = 600

QUOTE_MIN_CHARS = 12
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


def _angle_for(article: Article) -> str:
    """Pick an internal framing angle from an outlet's own headline/excerpt.

    Angles are never shown to readers as political labels; they only drive the
    comparison phrasing so different outlets sound distinct.
    """
    text = normalize_space(f"{article.title} {article.excerpt}").lower()
    tokens = tokenize(text)
    entity = proper_nouns(text)

    angle_keywords = {
        "community": {"community", "communities", "minority", "minorities", "christian", "muslim",
                      "hindu", "sikh", "caste", "tribal", "adivasi", "dalit", "convert", "converts",
                      "conversion", "communal", "sect", "minority"},
        "legal": {"court", "courts", "supreme", "high court", "hc", "sc", "verdict", "ruling", "order",
                  "judgment", "judgement", "petition", "appeal", "bench", "justice", "law", "legal",
                  "constitution", "article", "section", "act", "statute", "tribunal"},
        "policy": {"policy", "policies", "scheme", "schemes", "programme", "program", "mission",
                   "yojana", "abhiyan", "initiative", "plan", "roadmap", "framework", "guideline",
                   "regulation", "norm", "standard", "rule", "rules"},
        "political": {"bjp", "congress", "aap", "trs", "bjp", "tmc", "dmk", "aiadmk", "sp", "bsp",
                      "jdu", "ldf", "udf", "shiv", "ncp", "rjd", "lji", "akali", "mim", "party",
                      "minister", "cm", "chief", "pm", "prime", "president", "governor", "mlp",
                      "election", "vote", "votes", "poll", "polls", "campaign", "manifesto",
                      "seat", "seats", "candidate", "candidates", "alliance", "coalition"},
        "economic": {"rbi", "repo", "rate", "rates", "inflation", "gdp", "rupee", "dollar", "stock",
                     "market", "share", "shares", "sensex", "nifty", "bank", "banking", "loan",
                     "credit", "fiscal", "budget", "tax", "gst", "duty", "cess", "subsidy",
                     "price", "prices", "cost", "cheap", "expensive", "gst"},
        "human": {"death", "deaths", "killed", "injured", "hospital", "patient", "patients",
                  "doctor", "doctors", "nurse", "victim", "victims", "family", "families",
                  "child", "children", "woman", "women", "man", "men", "people", "person",
                  "rescue", "relief", "aid", "suffering", "pain", "agony"},
    }

    best_angle = "general"
    best_score = 0
    for angle, keywords in angle_keywords.items():
        score = sum(1 for token in tokens if token in keywords)
        score += sum(1 for name in entity if name in keywords)
        if score > best_score:
            best_score = score
            best_angle = angle

    return best_angle


THEME_SLOTS = ("morning", "evening", "night")
THEME_ANGLES = ("legal", "economic", "political", "policy", "community", "human", "general")
SLOT_PAPERS = {"morning": "#f8efdb", "evening": "#f7ead9", "night": "#e9edf1"}


def theme_slot_for(moment: datetime) -> str:
    """Edition slot by IST clock: morning (05-12), evening (12-20), night (else)."""
    from .models import IST

    hour = moment.astimezone(IST).hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 20:
        return "evening"
    return "night"


def edition_theme(articles: list[Article], moment: datetime) -> tuple[str, str]:
    """(slot, dominant angle) for an edition's colour theme.

    Slot comes from the IST time of the edition; angle is the most common
    internal framing angle across its articles (ties prefer the earliest
    entry in THEME_ANGLES, so a mixed day falls through to a specific angle
    only when one genuinely leads). Empty input -> general.
    """
    slot = theme_slot_for(moment)
    if not articles:
        return slot, "general"
    counts = Counter(_angle_for(article) for article in articles)
    angle = min(THEME_ANGLES, key=lambda name: (-counts.get(name, 0), THEME_ANGLES.index(name)))
    return slot, angle


def _split_templates() -> list[tuple[str, str]]:
    """Templates for the one-line comparison between two outlets.

    Each template takes outlet_a, angle_a, outlet_b, angle_b. Angles are
    internal descriptors; readers never see them as political labels.
    """
    return [
        "{outlet_a} leads with {angle_a}; {outlet_b} foregrounds {angle_b}. One story, two emphases.",
        "Where {outlet_a} sees {angle_a}, {outlet_b} sees {angle_b}.",
        "{outlet_a} highlights {angle_a}. {outlet_b} leads with {angle_b}.",
        "{outlet_a} puts {angle_a} first; {outlet_b} puts {angle_b} first.",
        "{outlet_a} reads it as {angle_a}. {outlet_b} reads it as {angle_b}.",
    ]


def _angle_readable(angle: str) -> str:
    """Human-friendly phrasing for an internal angle (never a political label)."""
    return {
        "community": "the community angle",
        "legal": "the legal angle",
        "policy": "the policy angle",
        "political": "the political angle",
        "economic": "the economic angle",
        "human": "the human angle",
        "general": "the story",
    }.get(angle, "the story")


def _panel_gist(angle: str, source_name: str) -> str:
    """One-sentence gist for an outlet's framing, grounded in its own text."""
    return {
        "community": f"{source_name} foregrounds how the event affects communities.",
        "legal": f"{source_name} foregrounds the legal and procedural angles.",
        "policy": f"{source_name} foregrounds the policy implications.",
        "political": f"{source_name} foregrounds the political dimensions.",
        "economic": f"{source_name} foregrounds the economic impact.",
        "human": f"{source_name} foregrounds the human impact.",
        "general": f"{source_name} covers the event from its own angle.",
    }.get(angle, f"{source_name} covers the event from its own angle.")


def deterministic_analysis(
    articles: list[Article],
    *,
    generated_at: str = "",
) -> dict[str, Any]:
    """Build a complete comparison from RSS text only, no LLM involved.

    Headline: shared keywords across outlets, in order.
    Split line: two outlets contrasted by internal framing angle.
    Panels: one per independent outlet, with a verbatim quote from its own text.
    Shared facts: keywords/entities that appear in at least two outlets.
    """
    from .models import iso_utc
    from datetime import datetime, timezone

    if not generated_at:
        generated_at = iso_utc(datetime.now(timezone.utc))

    independent = [a for a in articles if not a.wire_copy]
    framing = independent if len(independent) >= 2 else list(articles)

    headline = extractive_headline(framing)

    # Split line from the first two independent outlets (newest first).
    split = f"{len({a.source_id for a in articles})} outlets are covering this story. Their original headlines are side by side below."
    if len(framing) >= 2:
        a, b = framing[0], framing[1]
        angle_a = _angle_for(a)
        angle_b = _angle_for(b)
        import random
        template = _split_templates()[hash(f"{a.source_id}{b.source_id}") % len(_split_templates())]
        split = template.format(
            outlet_a=a.source_name,
            angle_a=_angle_readable(angle_a),
            outlet_b=b.source_name,
            angle_b=_angle_readable(angle_b),
        )

    # Panels: one per independent outlet, each with a verbatim quote.
    panels: list[dict[str, str]] = []
    for article in framing[:4]:
        source_id = article.source_id
        quote = find_verbatim_quote(article.title, article.title)
        quote_from = "headline"
        if quote is None:
            quote = find_verbatim_quote(article.excerpt, article.excerpt)
            quote_from = "excerpt"
        if quote is None:
            # Fall back to the first meaningful phrase of the headline.
            words = article.title.split()
            quote = " ".join(words[: min(8, len(words))]) if words else article.title
            quote_from = "headline"
        angle = _angle_for(article)
        panels.append(
            {
                "source_id": source_id,
                "label": f"{_angle_readable(angle).title()}",
                "gist": _panel_gist(angle, article.source_name),
                "quote": quote,
                "quote_from": quote_from,
            }
        )

    # Shared facts: entities appearing in at least two headlines/excerpts.
    all_entities: dict[str, set[str]] = {}
    for article in articles:
        text = normalize_space(f"{article.title} {article.excerpt}")
        ents = proper_nouns(text)
        all_entities[article.source_id] = ents

    entity_sources: dict[str, set[str]] = {}
    for source_id, ents in all_entities.items():
        for ent in ents:
            entity_sources.setdefault(ent, set()).add(source_id)

    shared_facts: list[dict[str, Any]] = []
    seen_entities: set[str] = set()
    for ent, sources in sorted(entity_sources.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(sources) < 2:
            continue
        if len(shared_facts) >= 4:
            break
        if ent in seen_entities:
            continue
        seen_entities.add(ent)
        cited = sorted(sources)
        shared_facts.append(
            {
                "fact": f"{ent.title()} is covered by {', '.join(cited)}.",
                "sources": cited,
            }
        )

    # Fallback: keyword-based facts if no shared entities found.
    if not shared_facts:
        all_tokens: dict[str, set[str]] = {}
        for article in articles:
            text = normalize_space(f"{article.title} {article.excerpt}").lower()
            toks = set(tokenize(text))
            all_tokens[article.source_id] = toks

        token_sources: dict[str, set[str]] = {}
        for source_id, toks in all_tokens.items():
            for tok in toks:
                token_sources.setdefault(tok, set()).add(source_id)

        seen_fact_stems: set[str] = set()
        for tok, sources in sorted(token_sources.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(sources) < 2:
                continue
            if len(shared_facts) >= 4:
                break
            stem = _stem(tok)
            if stem in seen_fact_stems:
                continue
            seen_fact_stems.add(stem)
            cited = sorted(sources)
            shared_facts.append(
                {
                    "fact": f"Multiple outlets report on {tok}.",
                    "sources": cited,
                }
            )

    return {
        "headline": headline,
        "split": split,
        "shared_facts": shared_facts,
        "panels": panels,
        "method": "deterministic",
        "model": "",
        "prompt_version": ANALYSIS_VERSION,
        "generated_at": generated_at,
    }


# ---------------------------------------------------------------------------
# Extractive fallback (ultra-simple, no framing)
# ---------------------------------------------------------------------------


def extractive_analysis(articles: list[Article], *, generated_at: str = "") -> dict[str, Any]:
    """Ultra-fallback: neutral headline only, no framing panels or facts."""
    from .models import iso_utc
    from datetime import datetime, timezone

    if not generated_at:
        generated_at = iso_utc(datetime.now(timezone.utc))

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
        "prompt_version": ANALYSIS_VERSION,
        "generated_at": generated_at,
    }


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
        "prompt_version": ANALYSIS_VERSION,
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


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def cache_key(articles: list[Article], model: str, prompt_version: str = ANALYSIS_VERSION) -> str:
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


# ---------------------------------------------------------------------------
# Orchestration for one story
# ---------------------------------------------------------------------------


def analyze_articles(
    articles: list[Article],
    *,
    cache: dict[str, Any] | None = None,
    now: datetime,
    log: Callable[[str], None] | None = None,
) -> AnalysisOutcome:
    """Build a deterministic comparison from RSS text only, no LLM involved.

    Results are cached by outlet set so re-runs with the same sources are free.
    """
    from .models import iso_utc

    now_iso = iso_utc(now)
    key = cache_key(articles, "", ANALYSIS_VERSION)
    entries = cache.setdefault("entries", {}) if cache is not None else {}
    cached = entries.get(key)
    if isinstance(cached, dict) and isinstance(cached.get("analysis"), dict):
        return AnalysisOutcome(analysis=dict(cached["analysis"]), status="cached", cache_key=key)

    analysis = deterministic_analysis(articles, generated_at=now_iso)

    if cache is not None:
        entries[key] = {"created_at": now_iso, "analysis": analysis}

    return AnalysisOutcome(
        analysis=analysis,
        status="deterministic",
        cache_key=key,
    )
