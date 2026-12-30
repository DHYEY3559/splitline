from splitline.textutil import (
    canonical_url,
    mark_index,
    normalize_title,
    proper_nouns,
    short_name,
    shingles,
    slugify,
    strip_html,
    tokenize,
    truncate,
)


def test_strip_html_removes_markup_and_scripts():
    raw = "<p>Hello <b>world</b></p><script>evil()</script><style>p{}</style><p>Again &amp; again</p>"
    assert strip_html(raw) == "Hello world Again & again"


def test_canonical_url_drops_tracking_fragments_and_duplicate_slashes():
    url = "https://Example.com:443/news//story?utm_source=rss&id=7&fbclid=abc#comments"
    assert canonical_url(url) == "https://example.com/news/story?id=7"


def test_canonical_url_rejects_non_http():
    assert canonical_url("javascript:alert(1)") == ""
    assert canonical_url("") == ""


def test_normalize_title_strips_site_suffix():
    assert normalize_title("Tamil Nadu moves SC against HC order | The Hindu") == "tamil nadu moves sc against hc order"


def test_tokenize_drops_stopwords_short_words_and_numbers():
    tokens = tokenize("The 3 BJP leaders oppose the new Bill in 2026")
    assert "the" not in tokens
    assert "new" not in tokens
    assert "3" not in tokens and "2026" not in tokens
    assert tokens == ["bjp", "leaders", "oppose", "bill"]


def test_proper_nouns_finds_people_and_places():
    entities = proper_nouns("Union Home Minister Amit Shah meets Tamil Nadu officials")
    assert {"amit", "shah", "tamil", "nadu"} <= entities


def test_truncate_prefers_word_boundary():
    assert truncate("Tamil Nadu moves Supreme Court", 16) == "Tamil Nadu…"
    assert truncate("Short", 16) == "Short"


def test_slugify_is_url_safe():
    assert slugify("Tamil Nadu moves SC against ‘quota’!") == "tamil-nadu-moves-sc-against-quota"
    assert slugify("!!!") == "story"


def test_short_name_and_mark_index():
    assert short_name("NDTV") == "NDTV"
    assert short_name("The New Indian Express") == "NIE"
    assert short_name("The Hindu") == "HIN"  # registry supplies explicit short labels
    assert 0 <= mark_index("the-hindu") < 6


def test_shingles():
    assert shingles(["a", "b", "c", "d"], 3) == {("a", "b", "c"), ("b", "c", "d")}
    assert shingles([], 3) == set()
