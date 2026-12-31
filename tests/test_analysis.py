from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone

import pytest

from splitline.analysis import (
    ANALYSIS_VERSION,
    AnalysisError,
    analyze_articles,
    cache_key,
    deterministic_analysis,
    edition_theme,
    extractive_analysis,
    extractive_headline,
    find_verbatim_quote,
    framing_articles,
    load_cache,
    parse_json_object,
    save_cache,
    theme_slot_for,
    validate_analysis,
)
from splitline.models import Article

HINDU_TITLE = "Tamil Nadu moves Supreme Court against Madras HC verdict scrapping quota for Christian communities"
EXPRESS_TITLE = "Tamil Nadu moves SC against Madras HC order striking down quota for Christian converts"
HINDU_EXCERPT = "The state appealed the order that struck down the quota for Christian converts."
EXPRESS_EXCERPT = "The appeal argues the High Court misread the 1950 presidential order on conversion."


@pytest.fixture
def pair(make_article):
    return [
        make_article("the-hindu", HINDU_TITLE, HINDU_EXCERPT),
        make_article("indian-express", EXPRESS_TITLE, EXPRESS_EXCERPT),
    ]


# ---------------------------------------------------------------------------
# Deterministic analysis
# ---------------------------------------------------------------------------


def test_deterministic_analysis_returns_grounded_output(pair):
    analysis = deterministic_analysis(pair, generated_at="2026-12-30T12:00:00Z")

    assert analysis["method"] == "deterministic"
    assert analysis["prompt_version"] == ANALYSIS_VERSION
    assert analysis["generated_at"] == "2026-12-30T12:00:00Z"
    assert len(analysis["headline"]) >= 3
    assert len(analysis["split"]) >= 20
    assert len(analysis["panels"]) >= 2
    for panel in analysis["panels"]:
        assert panel["source_id"] in {"the-hindu", "indian-express"}
        assert panel["quote"]
        assert panel["quote_from"] in ("headline", "excerpt")


def test_deterministic_analysis_quotes_are_verbatim(pair):
    analysis = deterministic_analysis(pair, generated_at="2026-12-30T12:00:00Z")

    by_source = {a.source_id: a for a in pair}
    for panel in analysis["panels"]:
        article = by_source[panel["source_id"]]
        source_text = article.title if panel["quote_from"] == "headline" else article.excerpt
        assert panel["quote"] in source_text, f"quote not in {panel['source_id']} {panel['quote_from']}"


def test_deterministic_analysis_panels_are_distinct_outlets(pair):
    analysis = deterministic_analysis(pair, generated_at="2026-12-30T12:00:00Z")
    ids = [panel["source_id"] for panel in analysis["panels"]]
    assert len(ids) == len(set(ids))


def test_deterministic_analysis_shared_facts_cite_two_sources(pair):
    analysis = deterministic_analysis(pair, generated_at="2026-12-30T12:00:00Z")
    for fact in analysis["shared_facts"]:
        assert len(fact["sources"]) >= 2
        for sid in fact["sources"]:
            assert sid in {"the-hindu", "indian-express"}


def test_deterministic_analysis_no_political_labels(pair):
    analysis = deterministic_analysis(pair, generated_at="2026-12-30T12:00:00Z")
    text = json.dumps(analysis, ensure_ascii=False).lower()
    for banned in ("right-wing", "leftwing", "left wing", "right wing", "conservative", "liberal"):
        assert banned not in text, f"banned political label found: {banned}"


# ---------------------------------------------------------------------------
# Extractive headline (unchanged logic)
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
    analysis = extractive_analysis(pair, generated_at="2026-12-30T12:00:00Z")
    assert analysis["method"] == "extractive"
    assert analysis["panels"] == []
    assert analysis["shared_facts"] == []
    assert "2 outlets" in analysis["split"]
    assert analysis["generated_at"] == "2026-12-30T12:00:00Z"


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


def test_validate_analysis_accepts_grounded_output(pair):
    result = validate_analysis(VALID_REPLY, pair, model="test/model", generated_at="2026-12-30T10:00:00Z")

    assert result["method"] == "llm"
    assert result["model"] == "test/model"
    assert result["prompt_version"] == ANALYSIS_VERSION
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
    raw["panels"][0]["quote"] = "order striking down quota for Christian converts"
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
# Cache
# ---------------------------------------------------------------------------


def test_cache_key_is_order_independent_and_source_sensitive(pair, make_article):
    base = cache_key(pair, "test/model")
    assert base == cache_key(list(reversed(pair)), "test/model")
    assert base != cache_key(pair, "other/model")
    assert base != cache_key(pair, "test/model", prompt_version="v2")
    extra = pair + [Article(source_id="mint", source_name="Mint", title="Another report on the same court case", url="https://example.test/mint", excerpt="Details.", published_at="2026-12-30T10:00:00Z")]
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


# ---------------------------------------------------------------------------
# analyze_articles orchestration (deterministic)
# ---------------------------------------------------------------------------

NOW = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)


def test_analyze_articles_uses_deterministic_and_caches(pair):
    cache = {"version": 1, "entries": {}}

    first = analyze_articles(pair, cache=cache, now=NOW)

    assert first.status == "deterministic"
    assert first.analysis["method"] == "deterministic"
    assert first.analysis["generated_at"] == "2026-12-30T12:00:00Z"
    assert list(cache["entries"]) == [first.cache_key]

    # Same outlet set: served from cache.
    second = analyze_articles(pair, cache=cache, now=NOW)
    assert second.status == "cached"
    assert second.analysis["headline"] == first.analysis["headline"]


def test_analyze_articles_without_cache_returns_deterministic(pair):
    outcome = analyze_articles(pair, cache=None, now=NOW)
    assert outcome.status == "deterministic"
    assert outcome.analysis["method"] == "deterministic"


def test_analyze_articles_different_outlets_change_key(pair, make_article):
    cache = {"version": 1, "entries": {}}
    first = analyze_articles(pair, cache=cache, now=NOW)
    extra = pair + [make_article("mint", "Another report on the same court case", "Details.")]
    second = analyze_articles(extra, cache=cache, now=NOW)
    assert first.cache_key != second.cache_key


def test_framing_articles_prefers_non_wire_copy(make_article):
    a = make_article("the-hindu", HINDU_TITLE, HINDU_EXCERPT)
    b = make_article("indian-express", EXPRESS_TITLE, EXPRESS_EXCERPT)
    c = make_article("mint", "Wire title", "Wire excerpt", wire_copy=True)
    assert [article.source_id for article in framing_articles([a, b, c])] == ["the-hindu", "indian-express"]
    # With only one independent outlet, wire copy is used rather than losing the story.
    assert len(framing_articles([a, c])) == 2


# ---------------------------------------------------------------------------
# Edition colour theme
# ---------------------------------------------------------------------------


def test_theme_slot_by_ist_hour():
    utc = timezone.utc
    # Drop slots: 00:30Z = 06:00 IST (morning), 05:30Z = 11:00 IST and
    # 09:30Z = 15:00 IST (evening), 14:30Z = 20:00 IST (night).
    assert theme_slot_for(datetime(2026, 12, 31, 0, 30, tzinfo=utc)) == "morning"
    assert theme_slot_for(datetime(2026, 12, 31, 5, 30, tzinfo=utc)) == "evening"
    assert theme_slot_for(datetime(2026, 12, 31, 9, 30, tzinfo=utc)) == "evening"
    assert theme_slot_for(datetime(2026, 12, 31, 14, 30, tzinfo=utc)) == "night"
    # Boundaries: 06:00 IST -> morning, 11:00 IST -> evening, 20:00 IST -> night
    assert theme_slot_for(datetime(2026, 12, 31, 0, 29, tzinfo=utc)) == "night"
    assert theme_slot_for(datetime(2026, 12, 31, 5, 29, tzinfo=utc)) == "morning"
    assert theme_slot_for(datetime(2026, 12, 31, 14, 29, tzinfo=utc)) == "evening"


def test_edition_theme_picks_dominant_angle(make_article):
    legal = [
        make_article("the-hindu", "Supreme Court verdict strikes down order in appeal", "The constitution bench judgment ruling will reshape law and legal procedure."),
        make_article("indian-express", "High Court ruling on petition upheld by justice bench", "The court order and statute were central to the legal appeal."),
    ]
    economic = [
        make_article("mint", "RBI repo rate decision as rupee dollar inflation sensex stock market falls", "Budget tax gst fiscal bank loan credit price pressure grows."),
        make_article("the-hindu", "Bank rates steady amid inflation and market share gains", "The rupee and dollar moved after the fiscal budget tax announcement."),
    ]
    morning = datetime(2026, 12, 31, 3, 0, tzinfo=timezone.utc)
    evening = datetime(2026, 12, 31, 11, 0, tzinfo=timezone.utc)

    assert edition_theme(legal, morning) == ("morning", "legal")
    assert edition_theme(economic, evening) == ("evening", "economic")
    assert edition_theme([], morning) == ("morning", "general")
