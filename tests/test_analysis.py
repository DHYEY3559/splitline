from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from splitline.analysis import (
    AnalysisError,
    PROMPT_VERSION,
    analyze_articles,
    build_messages,
    cache_key,
    extractive_analysis,
    extractive_headline,
    find_verbatim_quote,
    framing_articles,
    llm_calls_on_day,
    load_cache,
    parse_json_object,
    save_cache,
    validate_analysis,
)
from splitline.llm import LLMError, LLMResponse

HINDU_TITLE = "Tamil Nadu moves Supreme Court against Madras HC verdict scrapping quota for Christian communities"
EXPRESS_TITLE = "Tamil Nadu moves SC against Madras HC order striking down quota for Christian converts"
HINDU_EXCERPT = "The state appealed the order that struck down the quota for Christian converts."
EXPRESS_EXCERPT = "The appeal argues the High Court misread the 1950 presidential order on conversion."

VALID_REPLY = {
    "headline": "Tamil Nadu challenges quota ruling in Supreme Court",
    "split": "The reports focus on the legal challenge, with one leading on the community and the other on the conversion clause.",
    "shared_facts": [
        {
            "fact": "Tamil Nadu has appealed a Madras High Court ruling on the quota.",
            "sources": ["the-hindu", "indian-express"],
        }
    ],
    "panels": [
        {
            "source_id": "the-hindu",
            "label": "Community focus",
            "gist": "The Hindu leads with the effect of the verdict on Christian communities.",
            "quote": "scrapping quota for Christian communities",
        },
        {
            "source_id": "indian-express",
            "label": "Legal framing",
            "gist": "Indian Express foregrounds the High Court order and Christian converts.",
            "quote": "order striking down quota for Christian converts",
        },
    ],
}


@pytest.fixture
def pair(make_article):
    return [
        make_article("the-hindu", HINDU_TITLE, HINDU_EXCERPT),
        make_article("indian-express", EXPRESS_TITLE, EXPRESS_EXCERPT),
    ]


class FakeLLM:
    def __init__(self, content: str = "", error: Exception | None = None, model: str = "test/model"):
        self.config = SimpleNamespace(model=model)
        self.content = content
        self.error = error
        self.calls = 0

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return LLMResponse(content=self.content, model=self.config.model, usage={"total_tokens": 42}, attempts=1)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def test_build_messages_contains_only_supplied_rss_fields(pair):
    system, user = build_messages(pair, window_hours=36)
    payload = json.loads(user)

    assert "shared_facts" in system and "panels" in system
    assert "between 2 and 2 items" in system
    assert payload["outlet_count"] == 2
    assert [item["source_id"] for item in payload["outlets"]] == ["the-hindu", "indian-express"]
    first = payload["outlets"][0]
    assert first["title"] == HINDU_TITLE
    assert first["excerpt"] == HINDU_EXCERPT
    assert first["framing"] is True
    assert first["wire_copy"] is False
    assert "published_ist" in first


def test_build_messages_caps_panels_at_four(make_article):
    articles = [
        make_article(source_id=f"outlet-{index}", title=f"Headline number {index} about the same event") for index in range(6)
    ]
    system, _ = build_messages(articles)
    assert "between 2 and 4 items" in system


def test_build_messages_marks_wire_copy_as_not_for_framing(make_article):
    articles = [
        make_article("the-hindu", HINDU_TITLE, HINDU_EXCERPT),
        make_article("indian-express", EXPRESS_TITLE, EXPRESS_EXCERPT),
        make_article("mint", "Agencies: Tamil Nadu moves top court", "Syndicated copy.", wire_copy=True),
    ]
    _, user = build_messages(articles)
    outlets = {item["source_id"]: item for item in json.loads(user)["outlets"]}
    assert outlets["mint"]["wire_copy"] is True
    assert outlets["mint"]["framing"] is False
    assert outlets["the-hindu"]["framing"] is True


def test_framing_articles_prefers_non_wire_copy(make_article):
    a = make_article("the-hindu", HINDU_TITLE, HINDU_EXCERPT)
    b = make_article("indian-express", EXPRESS_TITLE, EXPRESS_EXCERPT)
    c = make_article("mint", "Wire title", "Wire excerpt", wire_copy=True)
    assert [article.source_id for article in framing_articles([a, b, c])] == ["the-hindu", "indian-express"]
    # With only one independent outlet, wire copy is used rather than losing the story.
    assert len(framing_articles([a, c])) == 2


# ---------------------------------------------------------------------------
# JSON parsing and quote matching
# ---------------------------------------------------------------------------


def test_parse_json_object_handles_fences_and_surrounding_text():
    text = 'Here you go:\n```json\n{"headline": "A story", "n": 1}\n```\nThanks.'
    assert parse_json_object(text) == {"headline": "A story", "n": 1}


@pytest.mark.parametrize("text", ["", "no json here", "[1, 2, 3]"])
def test_parse_json_object_rejects_non_objects(text):
    with pytest.raises(AnalysisError):
        parse_json_object(text)


def test_find_verbatim_quote_is_case_and_space_insensitive_but_restores_original():
    source = "Tata Trusts’ appointment of Neville Tata draws   scrutiny from the Charity Commissioner"
    quote = find_verbatim_quote("  tata trusts' appointMENT of neville tata draws scrutiny  ", source)
    assert quote == "Tata Trusts’ appointment of Neville Tata draws scrutiny"


def test_find_verbatim_quote_strips_model_ellipsis_and_quotes():
    source = HINDU_TITLE
    assert (
        find_verbatim_quote('"…scrapping quota for Christian communities…"', source)
        == "scrapping quota for Christian communities"
    )


def test_find_verbatim_quote_rejects_paraphrases_and_short_fragments():
    assert find_verbatim_quote("scrapping the quota for Christians", HINDU_TITLE) is None
    assert find_verbatim_quote("quota", HINDU_TITLE) is None
    assert find_verbatim_quote("", HINDU_TITLE) is None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validate_analysis_accepts_grounded_output(pair):
    result = validate_analysis(VALID_REPLY, pair, model="test/model", generated_at="2026-12-30T10:00:00Z")

    assert result["method"] == "llm"
    assert result["model"] == "test/model"
    assert result["prompt_version"] == PROMPT_VERSION
    assert result["headline"] == VALID_REPLY["headline"]
    assert result["panels"][0]["quote"] == "scrapping quota for Christian communities"
    assert result["panels"][0]["quote_from"] == "headline"
    assert result["shared_facts"][0]["sources"] == ["the-hindu", "indian-express"]


def test_validate_analysis_accepts_quote_from_excerpt(pair):
    raw = copy.deepcopy(VALID_REPLY)
    raw["panels"][0]["quote"] = "struck down the quota for Christian converts"
    result = validate_analysis(raw, pair)
    assert result["panels"][0]["quote_from"] == "excerpt"


def test_validate_analysis_deduplicates_citations_and_facts(pair):
    raw = copy.deepcopy(VALID_REPLY)
    raw["shared_facts"] = [
        {"fact": "Tamil Nadu has appealed a Madras High Court ruling on the quota.", "sources": ["the-hindu", "the-hindu", "indian-express"]},
        {"fact": "tamil nadu has appealed a madras high court ruling on the quota.", "sources": ["the-hindu", "indian-express"]},
    ]
    result = validate_analysis(raw, pair)
    assert len(result["shared_facts"]) == 1
    assert result["shared_facts"][0]["sources"] == ["the-hindu", "indian-express"]


def _mutate(mutator):
    raw = copy.deepcopy(VALID_REPLY)
    mutator(raw)
    return raw


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda raw: raw.update(headline=HINDU_TITLE), "copied an outlet's headline"),
        (lambda raw: raw.update(headline="Too short"), "headline"),
        (lambda raw: raw.update(headline=""), "headline"),
        (lambda raw: raw.update(split=""), "split"),
        (lambda raw: raw.update(shared_facts=[]), "shared_facts"),
        (lambda raw: raw["shared_facts"][0].update(sources=["the-hindu", "ndtv"]), "unknown source"),
        (lambda raw: raw["shared_facts"][0].update(sources=["the-hindu", "the-hindu"]), "at least two sources"),
        (lambda raw: raw["shared_facts"][0].update(sources=["the-hindu"]), "at least two sources"),
        (lambda raw: raw["shared_facts"][0].update(fact="Short"), "fact length"),
        (lambda raw: raw.update(panels=raw["panels"][:1]), "at least two outlets"),
        (lambda raw: raw["panels"][0].update(quote="scrapping the quota for Christians"), "verbatim"),
        (lambda raw: raw["panels"][1].update(source_id="the-hindu", quote="scrapping quota for Christian communities"), "repeats source"),
        (lambda raw: raw["panels"][0].update(source_id="ndtv"), "unknown source_id"),
        (lambda raw: raw["panels"][0].update(quote="short"), "verbatim"),
        (lambda raw: raw["panels"][0].update(label="Bad <b>label</b> and too many words here"), "label"),
        (lambda raw: raw["panels"].append(copy.deepcopy(raw["panels"][0])), "at most 2"),
        (lambda raw: raw["panels"][0].pop("gist"), "gist"),
        (lambda raw: raw["panels"][0].update(quote=123), "quote must be a string"),
        (lambda raw: raw.pop("headline"), "headline must be a string"),
    ],
)
def test_validate_analysis_rejects_bad_output(pair, mutator, message):
    with pytest.raises(AnalysisError, match=message):
        validate_analysis(_mutate(mutator), pair)


def test_validate_analysis_rejects_quote_borrowed_from_another_outlet(pair):
    raw = copy.deepcopy(VALID_REPLY)
    raw["panels"][0]["quote"] = "order striking down quota for Christian converts"  # Indian Express text
    with pytest.raises(AnalysisError, match="verbatim substring of the-hindu"):
        validate_analysis(raw, pair)


def test_validate_analysis_rejects_panel_from_wire_copy_only_outlet(make_article):
    articles = [
        make_article("the-hindu", HINDU_TITLE, HINDU_EXCERPT),
        make_article("indian-express", EXPRESS_TITLE, EXPRESS_EXCERPT),
        make_article("mint", "Rupee steady against dollar as RBI keeps repo rates unchanged", "The rupee ended flat."),
        make_article("ndtv", "Tamil Nadu moves top court on quota for Christian communities", "Syndicated copy of the report.", wire_copy=True),
    ]
    raw = copy.deepcopy(VALID_REPLY)
    raw["panels"].append(
        {
            "source_id": "ndtv",
            "label": "Wire copy",
            "gist": "NDTV carries syndicated copy of the same report without its own framing.",
            "quote": "Tamil Nadu moves top court on quota",
        }
    )
    with pytest.raises(AnalysisError, match="wire copy"):
        validate_analysis(raw, articles)


def test_validate_analysis_limits_panels_to_non_wire_outlets(make_article):
    # Only two outlets have independent copy, so a third panel is rejected outright.
    articles = [
        make_article("the-hindu", HINDU_TITLE, HINDU_EXCERPT),
        make_article("indian-express", EXPRESS_TITLE, EXPRESS_EXCERPT),
        make_article("ndtv", "Tamil Nadu moves top court on quota for Christian communities", "Syndicated copy.", wire_copy=True),
    ]
    assert [article.source_id for article in framing_articles(articles)] == ["the-hindu", "indian-express"]
    raw = copy.deepcopy(VALID_REPLY)
    raw["panels"].append(
        {
            "source_id": "ndtv",
            "label": "Wire copy",
            "gist": "NDTV carries syndicated copy of the same report without its own framing.",
            "quote": "Tamil Nadu moves top court on quota",
        }
    )
    with pytest.raises(AnalysisError, match="at most 2"):
        validate_analysis(raw, articles)


# ---------------------------------------------------------------------------
# Extractive fallback
# ---------------------------------------------------------------------------


def test_extractive_headline_uses_shared_words_in_order_with_acronyms(make_article):
    articles = [
        make_article("indian-express", EXPRESS_TITLE, EXPRESS_EXCERPT),
        make_article("the-hindu", HINDU_TITLE, HINDU_EXCERPT),
    ]
    headline = extractive_headline(articles)
    assert headline.startswith("Tamil Nadu Moves")
    assert "Madras" in headline
    assert "Quota" in headline
    assert "Christian" in headline
    assert len(headline.split()) <= 9


def test_extractive_headline_keeps_acronyms_and_drops_duplicate_stems(make_article):
    articles = [
        make_article("mint", "Repeat traffic offenders could lose driving licences; mandatory driving tests proposed", "x"),
        make_article("the-hindu", "New Year traffic plan: Repeat drunk driving can land offenders in jail for 2 years, ₹15,000 fine", "y"),
    ]
    headline = extractive_headline(articles)
    assert "Repeat" in headline and "Traffic" in headline and "Offenders" in headline
    assert headline.count("Driving") == 1

    aiims = extractive_headline(
        [
            make_article("mint", "Dedicated accommodation, dining facilities for attendants to be developed across all AIIMS: JP Nadda", "x"),
            make_article("the-hindu", "Patient attendants to get accommodation, dining facilities across all AIIMS, key institutes: Nadda", "y"),
        ]
    )
    assert "AIIMS" in aiims
    assert "Accommodation" in aiims and "Facilities" in aiims


def test_extractive_headline_handles_empty_input():
    assert extractive_headline([]) == "A story covered by multiple outlets"


def test_extractive_analysis_shape(pair):
    analysis = extractive_analysis(pair, generated_at="2026-12-30T10:00:00Z")
    assert analysis["method"] == "extractive"
    assert analysis["panels"] == []
    assert analysis["shared_facts"] == []
    assert "2 outlets" in analysis["split"]
    assert analysis["generated_at"] == "2026-12-30T10:00:00Z"


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def test_cache_key_is_order_independent_and_source_sensitive(pair, make_article):
    base = cache_key(pair, "test/model")
    assert base == cache_key(list(reversed(pair)), "test/model")
    assert base != cache_key(pair, "other/model")
    assert base != cache_key(pair, "test/model", prompt_version="v2")
    extra = pair + [make_article("mint", "Another report on the same court case", "Details.")]
    assert base != cache_key(extra, "test/model")
    pair[0].url = "https://example.test/changed"
    assert base != cache_key(pair, "test/model")


def test_save_cache_prunes_by_age_and_size(tmp_path):
    path = tmp_path / "content" / "cache" / "llm.json"
    now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    old = now - timedelta(days=20)
    cache = {
        "entries": {
            "old": {"created_at": old.strftime("%Y-%m-%dT%H:%M:%SZ"), "analysis": {"headline": "old"}},
            "a": {"created_at": "2026-12-20T10:00:00Z", "analysis": {"headline": "a"}},
            "b": {"created_at": "2026-12-29T10:00:00Z", "analysis": {"headline": "b"}},
            "c": {"created_at": "2026-12-30T10:00:00Z", "analysis": {"headline": "c"}},
            "broken": {"created_at": "not-a-date", "analysis": {}},
            "missing": {"analysis": {}},
        }
    }
    saved = save_cache(path, cache, now=now, retention_days=14, max_entries=2)

    assert set(saved["entries"]) == {"b", "c"}
    assert saved["entries"]["c"]["analysis"] == {"headline": "c"}
    assert load_cache(path) == saved


def test_load_cache_tolerates_missing_or_corrupt_files(tmp_path):
    path = tmp_path / "llm.json"
    assert load_cache(path) == {"version": 1, "entries": {}}
    path.write_text("{not json", encoding="utf-8")
    assert load_cache(path) == {"version": 1, "entries": {}}
    path.write_text('{"entries": []}', encoding="utf-8")
    assert load_cache(path) == {"version": 1, "entries": {}}


def test_llm_calls_on_day_uses_ist_calendar_day():
    cache = {
        "entries": {
            "late_dec30": {"created_at": "2026-12-30T18:29:00Z", "analysis": {}},  # 23:59 IST Dec 30
            "early_dec31": {"created_at": "2026-12-30T18:31:00Z", "analysis": {}},  # 00:01 IST Dec 31
            "dec31_morning": {"created_at": "2026-12-31T04:00:00Z", "analysis": {}},  # 09:30 IST Dec 31
            "bad": {"created_at": "nope", "analysis": {}},
        }
    }
    assert llm_calls_on_day(cache, datetime(2026, 12, 30, 18, 0, tzinfo=timezone.utc)) == 1
    assert llm_calls_on_day(cache, datetime(2026, 12, 31, 5, 0, tzinfo=timezone.utc)) == 2


# ---------------------------------------------------------------------------
# analyze_articles orchestration
# ---------------------------------------------------------------------------

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)


def test_analyze_articles_uses_llm_and_caches_valid_result(pair):
    cache = {"version": 1, "entries": {}}
    llm = FakeLLM(content=json.dumps(VALID_REPLY))

    first = analyze_articles(
        pair, llm=llm, cache=cache, allow_call=True, window_hours=36, now=NOW, model="test/model"
    )

    assert first.status == "llm"
    assert first.analysis["method"] == "llm"
    assert first.analysis["generated_at"] == "2026-12-30T12:00:00Z"
    assert first.attempts == 1
    assert first.usage["total_tokens"] == 42
    assert list(cache["entries"]) == [first.cache_key]
    assert llm.calls == 1

    # Same outlet set: served from cache, no second API call.
    second = analyze_articles(
        pair, llm=llm, cache=cache, allow_call=True, window_hours=36, now=NOW, model="test/model"
    )
    assert second.status == "cached"
    assert second.analysis["headline"] == VALID_REPLY["headline"]
    assert llm.calls == 1


def test_analyze_articles_does_not_cache_invalid_output(pair):
    cache = {"version": 1, "entries": {}}
    bad = copy.deepcopy(VALID_REPLY)
    bad["panels"][0]["quote"] = "a quote that nobody wrote"
    llm = FakeLLM(content=json.dumps(bad))

    outcome = analyze_articles(
        pair, llm=llm, cache=cache, allow_call=True, window_hours=36, now=NOW, model="test/model"
    )

    assert outcome.status == "fallback"
    assert "verbatim" in outcome.detail
    assert outcome.analysis["method"] == "extractive"
    assert cache["entries"] == {}
    assert llm.calls == 1


def test_analyze_articles_handles_llm_errors_without_caching(pair):
    cache = {"version": 1, "entries": {}}
    llm = FakeLLM(error=LLMError("HTTP 503", status=503, retryable=True))

    outcome = analyze_articles(
        pair, llm=llm, cache=cache, allow_call=True, window_hours=36, now=NOW, model="test/model"
    )

    assert outcome.status == "fallback"
    assert "HTTP 503" in outcome.detail
    assert outcome.analysis["method"] == "extractive"
    assert cache["entries"] == {}


def test_analyze_articles_skips_llm_when_not_allowed_or_missing(pair):
    cache = {"version": 1, "entries": {}}
    llm = FakeLLM(content=json.dumps(VALID_REPLY))

    skipped = analyze_articles(pair, llm=llm, cache=cache, allow_call=False, window_hours=36, now=NOW, model="test/model")
    assert skipped.status == "extractive"
    assert llm.calls == 0

    disabled = analyze_articles(pair, llm=None, cache=cache, allow_call=True, window_hours=36, now=NOW)
    assert disabled.status == "extractive"
    assert disabled.analysis["method"] == "extractive"
