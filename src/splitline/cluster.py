"""Group articles about the same event and flag syndicated copies.

The rules are deliberately simple and local: TF-IDF cosine similarity on headline
and excerpt, headline overlap and shared proper nouns, bounded by time. Precision
matters more than recall — a false comparison is worse than a missing one.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from .models import Article
from .textutil import jaccard, proper_nouns, shingles, title_tokens, tokenize

# Tuned on live Indian feeds: 0.32 keeps distinct events apart while catching
# pairs that use different verbs/nouns for the same event ("moves SC" vs "moves
# Supreme Court"). Precision still comes mostly from entities + title overlap.
DEFAULT_THRESHOLD = 0.32
WIRE_SHINGLE_THRESHOLD = 0.72
WIRE_TOKEN_THRESHOLD = 0.86


@dataclass
class Cluster:
    articles: list[Article] = field(default_factory=list)

    @property
    def source_ids(self) -> set[str]:
        return {article.source_id for article in self.articles}

    @property
    def independent_source_ids(self) -> set[str]:
        return {article.source_id for article in self.articles if not article.wire_copy}

    @property
    def latest_published_at(self) -> str:
        return max((article.published_at for article in self.articles), default="")

    def sort_key(self) -> tuple:
        return (
            len(self.independent_source_ids),
            len(self.source_ids),
            self.latest_published_at,
        )


@dataclass
class _Features:
    article: Article
    vector: dict[str, float] = field(default_factory=dict)
    norm: float = 0.0
    title_tokens: set[str] = field(default_factory=set)
    entities: set[str] = field(default_factory=set)
    timestamp: float = 0.0


def _weighted_tokens(article: Article) -> list[str]:
    # Headlines carry the clearest signal, so they count twice in the TF vector.
    return tokenize(article.title) * 2 + tokenize(article.excerpt)


def _build_features(articles: list[Article]) -> list[_Features]:
    token_lists = [_weighted_tokens(article) for article in articles]
    doc_count = len(articles)
    df: Counter[str] = Counter()
    for tokens in token_lists:
        df.update(set(tokens))
    features: list[_Features] = []
    for article, tokens in zip(articles, token_lists):
        counts = Counter(tokens)
        vector: dict[str, float] = {}
        for token, count in counts.items():
            idf = math.log((doc_count + 1) / (df[token] + 0.6)) + 1.0
            vector[token] = (1.0 + math.log(count)) * idf
        norm = math.sqrt(sum(value * value for value in vector.values()))
        features.append(
            _Features(
                article=article,
                vector=vector,
                norm=norm,
                title_tokens=title_tokens(article.title),
                entities=proper_nouns(article.title),
                timestamp=article.published_dt.timestamp(),
            )
        )
    return features


def _cosine(left: _Features, right: _Features) -> float:
    if not left.vector or not right.vector or left.norm == 0 or right.norm == 0:
        return 0.0
    if len(left.vector) > len(right.vector):
        left, right = right, left
    dot = sum(value * right.vector.get(token, 0.0) for token, value in left.vector.items())
    return dot / (left.norm * right.norm)


def pair_score(left: _Features, right: _Features) -> float:
    """Similarity in [0, 1]. Missing entity signals are reweighted, not treated as zero."""
    cosine = _cosine(left, right)
    title_overlap = jaccard(left.title_tokens, right.title_tokens)
    if left.entities and right.entities:
        entity_overlap = jaccard(left.entities, right.entities)
        return 0.60 * cosine + 0.25 * title_overlap + 0.15 * entity_overlap
    return (0.60 * cosine + 0.25 * title_overlap) / 0.85


def _mark_wire_copies(cluster_articles: list[Article]) -> None:
    """Flag articles that are near-identical to an earlier article from another outlet."""
    for article in cluster_articles:
        article.wire_copy = False
    ordered = sorted(cluster_articles, key=lambda article: (article.published_at, article.source_id))
    signatures: list[tuple[str, set[tuple[str, ...]], set[str]]] = []
    for article in ordered:
        tokens = tokenize(article.title) + tokenize(article.excerpt)
        signature = (article.source_id, shingles(tokens, 3), set(tokens))
        article_sig = signature
        for earlier_source, earlier_shingles, earlier_tokens in signatures:
            if earlier_source == article.source_id:
                continue
            if (
                jaccard(article_sig[1], earlier_shingles) >= WIRE_SHINGLE_THRESHOLD
                or jaccard(article_sig[2], earlier_tokens) >= WIRE_TOKEN_THRESHOLD
            ):
                article.wire_copy = True
                break
        signatures.append(article_sig)


def build_clusters(
    articles: list[Article],
    *,
    window_hours: float = 36.0,
    threshold: float = DEFAULT_THRESHOLD,
    max_articles: int = 8,
    min_sources: int = 2,
) -> list[Cluster]:
    """Greedy, time-bounded clustering. Returns publishable clusters, strongest first."""
    if not articles:
        return []
    ordered = sorted(articles, key=lambda article: article.published_at, reverse=True)
    features = _build_features(ordered)
    bucket: list[list[_Features]] = []

    for candidate in features:
        best_index = -1
        best_score = 0.0
        for index, members in enumerate(bucket):
            if len(members) >= max_articles:
                continue
            if any(member.article.source_id == candidate.article.source_id for member in members):
                continue
            window_seconds = window_hours * 3600.0
            score = 0.0
            for member in members:
                if abs(candidate.timestamp - member.timestamp) > window_seconds:
                    continue
                score = max(score, pair_score(candidate, member))
            if score >= threshold and score > best_score:
                best_score = score
                best_index = index
        if best_index >= 0:
            bucket[best_index].append(candidate)
        else:
            bucket.append([candidate])

    clusters: list[Cluster] = []
    for members in bucket:
        cluster_articles = [member.article for member in members]
        if len({article.source_id for article in cluster_articles}) < min_sources:
            continue
        _mark_wire_copies(cluster_articles)
        # Two outlets running the same syndicated copy is not a framing split:
        # require at least two outlets whose copy is not near-identical.
        if len({a.source_id for a in cluster_articles if not a.wire_copy}) < min_sources:
            continue
        cluster_articles.sort(key=lambda article: article.published_at, reverse=True)
        # Drop surplus wire copies first if a cluster is larger than the display cap.
        if len(cluster_articles) > max_articles:
            non_wire = [a for a in cluster_articles if not a.wire_copy]
            wire = [a for a in cluster_articles if a.wire_copy]
            cluster_articles = (non_wire + wire)[:max_articles]
        clusters.append(Cluster(articles=cluster_articles))

    clusters.sort(key=lambda cluster: cluster.sort_key(), reverse=True)
    return clusters
