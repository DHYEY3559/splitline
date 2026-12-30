from __future__ import annotations

from splitline.cluster import build_clusters

TAMIL_1 = "Tamil Nadu moves Supreme Court against Madras HC verdict scrapping quota for Christian communities"
TAMIL_2 = "Tamil Nadu moves SC against Madras HC order striking down quota for Christian converts"
RUPEE = "Rupee steady against dollar as RBI keeps repo rates unchanged"
RUPEE_2 = "Rupee holds steady as RBI leaves key interest rate unchanged"


def test_same_event_from_two_outlets_is_clustered(make_article):
    articles = [
        make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota for Christian converts."),
        make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 presidential order."),
        make_article("mint", RUPEE, "The rupee ended flat after the central bank kept rates unchanged."),
    ]

    clusters = build_clusters(articles)

    assert len(clusters) == 1
    assert clusters[0].source_ids == {"the-hindu", "indian-express"}
    assert clusters[0].independent_source_ids == {"the-hindu", "indian-express"}


def test_different_stories_are_not_clustered(make_article):
    articles = [
        make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota for Christian converts."),
        make_article("mint", RUPEE, "The rupee ended flat after the central bank kept rates unchanged."),
    ]
    assert build_clusters(articles) == []


def test_one_article_per_outlet(make_article):
    articles = [
        make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota."),
        make_article("the-hindu", TAMIL_2, "The state moved the Supreme Court against the Madras High Court order.", published_at="2026-12-30T10:05:00Z"),
    ]
    # Both belong to the same outlet, so there is no multi-outlet story.
    assert build_clusters(articles) == []


def test_cluster_caps_articles_per_outlet(make_article):
    articles = [
        make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota.", published_at="2026-12-30T10:00:00Z"),
        make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order.", published_at="2026-12-30T10:10:00Z"),
        make_article("the-hindu", "Tamil Nadu moves top court against Madras HC quota verdict", "A second report from the same outlet.", published_at="2026-12-30T10:20:00Z"),
    ]
    clusters = build_clusters(articles)
    assert len(clusters) == 1
    cluster = clusters[0]
    assert len(cluster.articles) == 2
    assert len({article.source_id for article in cluster.articles}) == 2


def test_wire_copy_is_flagged_and_does_not_replace_independent_coverage(make_article):
    wire_title = "Parliament passes Railways Amendment Bill after debate in Lok Sabha"
    wire_excerpt = (
        "Parliament on Tuesday passed the Railways Amendment Bill after a detailed debate, "
        "with the government rejecting opposition claims that it opens the door to privatisation."
    )
    articles = [
        make_article("the-hindu", wire_title, wire_excerpt, published_at="2026-12-30T08:00:00Z"),
        make_article("mint", wire_title, wire_excerpt, published_at="2026-12-30T09:00:00Z"),
        make_article(
            "indian-express",
            "Railways Amendment Bill passes in Parliament as Ashwini Vaishnaw rejects privatisation fears",
            "The Railways Amendment Bill was cleared by Parliament after the government rejected opposition claims of privatisation.",
            published_at="2026-12-30T10:00:00Z",
        ),
    ]
    clusters = build_clusters(articles)
    assert len(clusters) == 1
    flagged = {article.source_id: article.wire_copy for article in clusters[0].articles}
    assert flagged == {"the-hindu": False, "mint": True, "indian-express": False}
    assert clusters[0].independent_source_ids == {"the-hindu", "indian-express"}


def test_story_with_only_syndicated_copy_is_dropped(make_article):
    wire_title = "Parliament passes Railways Amendment Bill after debate in Lok Sabha"
    wire_excerpt = (
        "Parliament on Tuesday passed the Railways Amendment Bill after a detailed debate, "
        "with the government rejecting opposition claims that it opens the door to privatisation."
    )
    articles = [
        make_article("the-hindu", wire_title, wire_excerpt, published_at="2026-12-30T08:00:00Z"),
        make_article("mint", wire_title, wire_excerpt, published_at="2026-12-30T09:00:00Z"),
    ]
    assert build_clusters(articles) == []


def test_cluster_respects_time_window(make_article):
    articles = [
        make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota.", published_at="2026-12-28T10:00:00Z"),
        make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order.", published_at="2026-12-30T10:00:00Z"),
    ]
    assert build_clusters(articles, window_hours=36) == []
    assert len(build_clusters(articles, window_hours=72)) == 1


def test_min_sources_setting_is_respected(make_article):
    articles = [
        make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota."),
        make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order."),
    ]
    assert build_clusters(articles, min_sources=3) == []


def test_stronger_stories_sort_first(make_article):
    articles = [
        make_article("mint", RUPEE, "The rupee ended flat after the central bank kept rates unchanged."),
        make_article("indian-express", RUPEE_2, "The rupee held steady after the RBI left the key interest rate unchanged."),
        make_article("the-hindu", TAMIL_1, "The state appealed the order that struck down the quota."),
        make_article("indian-express", TAMIL_2, "The appeal argues the High Court misread the 1950 order.", published_at="2026-12-30T11:00:00Z"),
        make_article("mint", "Tamil Nadu govt moves Supreme Court against Madras High Court quota order", "The state challenged the verdict on Christian converts.", published_at="2026-12-30T11:30:00Z"),
    ]
    clusters = build_clusters(articles)
    assert len(clusters) == 2
    assert len(clusters[0].source_ids) == 3
    assert clusters[0].source_ids == {"the-hindu", "indian-express", "mint"}
