#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from helios_network import AttributeScope, AttributeType, HeliosUMAP, read_xnet


DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_CSV = Path(__file__).resolve().parent / "Data" / "Ukraine_tweets.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output" / "ukraine_tweets_dynamic_umap.xnet"
DEFAULT_CLUSTER_REPORT = Path(__file__).resolve().parent / "output" / "ukraine_tweets_clusters.json"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"(?u)(?:[#@]?[a-z][a-z0-9_']+|\d+[a-z]*)")
STOPWORDS = {
    "a", "about", "after", "again", "all", "am", "an", "and", "are", "as", "at", "be", "because",
    "been", "before", "being", "but", "by", "can", "could", "did", "do", "does", "doing", "don",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having",
    "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
    "ourselves", "out", "over", "own", "rt", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "you", "your", "yours", "yourself", "yourselves",
}

XNET_TYPE_TOKENS = {
    int(AttributeType.String): "s",
    int(AttributeType.Float): "f",
    int(AttributeType.Double): "f",
    int(AttributeType.Integer): "i",
    int(AttributeType.UnsignedInteger): "u",
    int(AttributeType.Category): "c",
    int(AttributeType.BigInteger): "I",
    int(AttributeType.UnsignedBigInteger): "U",
}


@dataclass(slots=True)
class TweetRecord:
    text: str
    tweet_id: str
    username: str
    datetime: str
    language: str
    duplicate_count: int


@dataclass(slots=True)
class ClusterSummary:
    cluster_id: int
    name: str
    size: int
    top_terms: list[dict[str, float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a graph-only Helios dynamic UMAP XNET from unique tweets using MPNETv2 embeddings.",
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cluster-report", type=Path, default=DEFAULT_CLUSTER_REPORT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--text-column", default="Text")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", help="auto, mps, cuda, or cpu")
    parser.add_argument("--limit", type=int, default=None, help="Optional development limit; omit for all unique tweets.")
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.08)
    parser.add_argument("--negative-sample-rate", type=float, default=5.0)
    parser.add_argument("--random-state", type=int, default=13)
    parser.add_argument("--cluster-method", choices=("minibatch-kmeans", "hdbscan"), default="minibatch-kmeans")
    parser.add_argument("--cluster-count", type=int, default=48)
    parser.add_argument("--cluster-min-size", type=int, default=80)
    parser.add_argument("--cluster-min-samples", type=int, default=None)
    parser.add_argument("--terms-per-cluster", type=int, default=12)
    parser.add_argument("--min-ngram-count", type=int, default=5)
    parser.add_argument("--prior-strength", type=float, default=0.01)
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return SPACE_RE.sub(" ", str(text or "").strip())


def read_unique_tweets(path: Path, text_column: str, limit: int | None) -> list[TweetRecord]:
    records: dict[str, TweetRecord] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if text_column not in (reader.fieldnames or []):
            raise ValueError(f'Column "{text_column}" was not found in {path}')
        for row in reader:
            text = normalize_text(row.get(text_column, ""))
            if not text:
                continue
            key = text.casefold()
            if key in records:
                records[key].duplicate_count += 1
            else:
                records[key] = TweetRecord(
                    text=text,
                    tweet_id=normalize_text(row.get("Tweet Id", "")),
                    username=normalize_text(row.get("Username", "")),
                    datetime=normalize_text(row.get("Datetime", "")),
                    language=normalize_text(row.get("Language", "")),
                    duplicate_count=1,
                )
                if limit is not None and len(records) >= limit:
                    break
    return list(records.values())


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def text_fingerprint(texts: Iterable[str], model: str) -> str:
    digest = hashlib.sha256()
    digest.update(model.encode("utf-8"))
    for text in texts:
        digest.update(b"\0")
        digest.update(text.encode("utf-8", errors="replace"))
    return digest.hexdigest()[:20]


def load_or_compute_embeddings(
    records: list[TweetRecord],
    *,
    model_name: str,
    cache_dir: Path,
    batch_size: int,
    device: str,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    texts = [record.text for record in records]
    fingerprint = text_fingerprint(texts, model_name)
    cache_path = cache_dir / f"mpnetv2-{fingerprint}-{len(texts)}.npy"
    manifest_path = cache_path.with_suffix(".json")
    if cache_path.exists() and manifest_path.exists():
        return np.load(cache_path)

    from sentence_transformers import SentenceTransformer

    resolved_device = resolve_device(device)
    print(f"Embedding {len(texts):,} unique tweets with {model_name} on {resolved_device}", file=sys.stderr)
    model = SentenceTransformer(model_name, device=resolved_device)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32, copy=False)
    np.save(cache_path, embeddings)
    manifest_path.write_text(
        json.dumps(
            {
                "model": model_name,
                "device": resolved_device,
                "tweet_count": len(texts),
                "dimension": int(embeddings.shape[1]),
                "cache": cache_path.name,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return embeddings


def cluster_embeddings(
    embeddings: np.ndarray,
    *,
    method: str,
    cluster_count: int,
    min_size: int,
    min_samples: int | None,
    random_state: int,
) -> np.ndarray:
    if method == "hdbscan":
        from sklearn.cluster import HDBSCAN

        clusterer = HDBSCAN(
            min_cluster_size=max(2, int(min_size)),
            min_samples=None if min_samples is None else max(1, int(min_samples)),
            metric="euclidean",
            n_jobs=-1,
        )
        return np.asarray(clusterer.fit_predict(embeddings), dtype=np.int32)

    from sklearn.cluster import MiniBatchKMeans

    count = min(max(2, int(cluster_count)), int(embeddings.shape[0]))
    clusterer = MiniBatchKMeans(
        n_clusters=count,
        batch_size=4096,
        n_init="auto",
        random_state=random_state,
        reassignment_ratio=0.01,
        verbose=0,
    )
    return np.asarray(clusterer.fit_predict(embeddings), dtype=np.int32)


def tokenize_ngrams(text: str) -> list[str]:
    cleaned = URL_RE.sub(" ", text.lower())
    tokens = [token.lstrip("#@") for token in TOKEN_RE.findall(cleaned)]
    tokens = [token for token in tokens if len(token) > 1 and token not in STOPWORDS]
    terms: list[str] = []
    for ngram_size in (1, 2, 3):
        if len(tokens) < ngram_size:
            continue
        for index in range(0, len(tokens) - ngram_size + 1):
            terms.append(" ".join(tokens[index : index + ngram_size]))
    return terms


def fighting_words(
    records: list[TweetRecord],
    clusters: np.ndarray,
    *,
    min_count: int,
    prior_strength: float,
    terms_per_cluster: int,
) -> list[ClusterSummary]:
    cluster_counts: dict[int, Counter[str]] = defaultdict(Counter)
    cluster_token_totals: Counter[int] = Counter()
    cluster_sizes: Counter[int] = Counter(int(cluster_id) for cluster_id in clusters.tolist())
    global_counts: Counter[str] = Counter()

    for record, cluster_id_raw in zip(records, clusters.tolist()):
        cluster_id = int(cluster_id_raw)
        terms = tokenize_ngrams(record.text)
        counts = Counter(terms)
        cluster_counts[cluster_id].update(counts)
        global_counts.update(counts)
        cluster_token_totals[cluster_id] += sum(counts.values())

    vocabulary = {
        term: count
        for term, count in global_counts.items()
        if count >= min_count
    }
    global_total = sum(vocabulary.values())
    prior_total = max(float(prior_strength) * max(1, global_total), 1.0)

    summaries: list[ClusterSummary] = []
    for cluster_id in sorted(cluster_sizes):
        in_counts = cluster_counts[cluster_id]
        in_total = sum(count for term, count in in_counts.items() if term in vocabulary)
        out_total = max(0, global_total - in_total)
        scored: list[tuple[str, float]] = []
        for term, global_count in vocabulary.items():
            count_in = in_counts.get(term, 0)
            count_out = global_count - count_in
            if count_in <= 0:
                continue
            alpha = prior_total * (global_count / max(1, global_total))
            log_odds_in = math.log((count_in + alpha) / max(1e-12, in_total + prior_total - count_in - alpha))
            log_odds_out = math.log((count_out + alpha) / max(1e-12, out_total + prior_total - count_out - alpha))
            variance = (1.0 / (count_in + alpha)) + (1.0 / (count_out + alpha))
            z_score = (log_odds_in - log_odds_out) / math.sqrt(max(variance, 1e-12))
            scored.append((term, z_score))
        scored.sort(key=lambda item: item[1], reverse=True)
        top = scored[:terms_per_cluster]
        name = " / ".join(term for term, _ in top[:3]) if cluster_id >= 0 else "noise"
        summaries.append(
            ClusterSummary(
                cluster_id=cluster_id,
                name=name or f"cluster {cluster_id}",
                size=int(cluster_sizes[cluster_id]),
                top_terms=[{"term": term, "z": float(score)} for term, score in top],
            )
        )
    return summaries


def assign_node_attributes(
    network,
    records: list[TweetRecord],
    clusters: np.ndarray,
    summaries: list[ClusterSummary],
    *,
    model_name: str,
    source_csv: Path,
    cluster_method: str,
) -> None:
    summary_by_id = {summary.cluster_id: summary for summary in summaries}
    cluster_names = [summary_by_id[int(cluster_id)].name for cluster_id in clusters.tolist()]
    cluster_keywords = [
        ", ".join(term["term"] for term in summary_by_id[int(cluster_id)].top_terms[:8])
        for cluster_id in clusters.tolist()
    ]

    network.define_attribute(AttributeScope.Node, "Label", AttributeType.String, 1)
    network.define_attribute(AttributeScope.Node, "tweet_text", AttributeType.String, 1)
    network.define_attribute(AttributeScope.Node, "tweet_id", AttributeType.String, 1)
    network.define_attribute(AttributeScope.Node, "username", AttributeType.String, 1)
    network.define_attribute(AttributeScope.Node, "tweet_datetime", AttributeType.String, 1)
    network.define_attribute(AttributeScope.Node, "language", AttributeType.String, 1)
    network.define_attribute(AttributeScope.Node, "duplicate_count", AttributeType.UnsignedInteger, 1)
    network.define_attribute(AttributeScope.Node, "cluster_id", AttributeType.Integer, 1)
    network.define_attribute(AttributeScope.Node, "cluster_name", AttributeType.String, 1)
    network.define_attribute(AttributeScope.Node, "cluster_keywords", AttributeType.String, 1)

    network.nodes["Label"] = [record.text[:160] for record in records]
    network.nodes["tweet_text"] = [record.text for record in records]
    network.nodes["tweet_id"] = [record.tweet_id for record in records]
    network.nodes["username"] = [record.username for record in records]
    network.nodes["tweet_datetime"] = [record.datetime for record in records]
    network.nodes["language"] = [record.language for record in records]
    network.nodes["duplicate_count"] = [record.duplicate_count for record in records]
    network.nodes["cluster_id"] = [int(value) for value in clusters.tolist()]
    network.nodes["cluster_name"] = cluster_names
    network.nodes["cluster_keywords"] = cluster_keywords

    non_noise_clusters = [summary for summary in summaries if summary.cluster_id >= 0]
    network["dataset_name"] = "ukraine_tweets_mpnetv2_dynamic_umap"
    network["source_csv"] = str(source_csv)
    network["embedding_model"] = model_name
    network["embedding_kind"] = "MPNETv2"
    network["tweet_count_unique"] = int(len(records))
    network["cluster_count"] = int(len(non_noise_clusters))
    network["cluster_method"] = f"sklearn.{cluster_method} over normalized MPNETv2 embeddings"
    network["cluster_label_method"] = "fighting_words_log_odds_z_score_1_2_3_grams"


def quote_xnet(value: object) -> str:
    text = "" if value is None else str(value)
    escaped = (
        text.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace('"', '\\"')
    )
    return f'"{escaped}"'


def format_number(value: object) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            return "0"
        return format(value, ".9g")
    return str(int(value)) if isinstance(value, (int, np.integer)) else str(value)


def xnet_type_token(info: dict) -> str:
    attr_type = int(info["type"])
    dimension = int(info.get("dimension", 1) or 1)
    base = XNET_TYPE_TOKENS.get(attr_type)
    if base is None:
        raise TypeError(f"Unsupported XNET attribute type id {attr_type}")
    if attr_type == int(AttributeType.Double):
        base = "f"
    if dimension > 1:
        if attr_type == int(AttributeType.String):
            raise TypeError("XNET does not support vector string attributes")
        return f"{base}{dimension}"
    return base


def format_xnet_value(value: object, info: dict) -> str:
    attr_type = int(info["type"])
    dimension = int(info.get("dimension", 1) or 1)
    if attr_type == int(AttributeType.String):
        return quote_xnet(value)
    if dimension > 1:
        return " ".join(format_number(component) for component in value)
    return format_number(value)


def write_xnet_text(network, path: Path) -> None:
    """Write XNET 1.0.0 text from a helios_network.Network.

    The native Python extension can currently save BXNET/ZXNET here but fails
    on text XNET in this checkout, so this keeps the graph construction in
    helios_network and emits the documented XNET grammar directly.
    """

    lines: list[str] = ["#XNET 1.0.0", f"#vertices {int(network.node_count())}"]

    for name in network.list_attributes(AttributeScope.Network):
        info = network.attribute_info(AttributeScope.Network, name)
        lines.append(f"#g {quote_xnet(name)} {xnet_type_token(info)}")
        lines.append(format_xnet_value(network[name], info))

    lines.append(f"#edges {'directed' if bool(network.is_directed) else 'undirected'}")
    for source, target in network.edge_pairs():
        lines.append(f"{int(source)} {int(target)}")

    for name in network.list_attributes(AttributeScope.Node):
        info = network.attribute_info(AttributeScope.Node, name)
        lines.append(f"#v {quote_xnet(name)} {xnet_type_token(info)}")
        for value in network.nodes[name]:
            lines.append(format_xnet_value(value, info))

    if "_original_ids_" not in set(network.list_attributes(AttributeScope.Node)):
        lines.append('#v "_original_ids_" s')
        lines.extend(quote_xnet(index) for index in range(int(network.node_count())))

    for name in network.list_attributes(AttributeScope.Edge):
        info = network.attribute_info(AttributeScope.Edge, name)
        lines.append(f"#e {quote_xnet(name)} {xnet_type_token(info)}")
        for value in network.edges[name]:
            lines.append(format_xnet_value(value, info))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    records = read_unique_tweets(args.csv, args.text_column, args.limit)
    if not records:
        raise RuntimeError(f"No tweet text was found in {args.csv}")

    embeddings = load_or_compute_embeddings(
        records,
        model_name=args.model,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        device=args.device,
    )

    clusters = cluster_embeddings(
        embeddings,
        method=args.cluster_method,
        cluster_count=args.cluster_count,
        min_size=args.cluster_min_size,
        min_samples=args.cluster_min_samples,
        random_state=args.random_state,
    )
    summaries = fighting_words(
        records,
        clusters,
        min_count=args.min_ngram_count,
        prior_strength=args.prior_strength,
        terms_per_cluster=args.terms_per_cluster,
    )

    print("Building graph-only Helios dynamic UMAP network", file=sys.stderr)
    exporter = HeliosUMAP(
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        spread=1.0,
        n_components=2,
        metric="cosine",
        negative_sample_rate=args.negative_sample_rate,
        repulsion_strength=1.0,
        init="spectral",
        random_state=args.random_state,
        transform_seed=args.random_state,
        low_memory=True,
        build_knn_network=False,
        prefer_pynndescent=True,
    )
    network = exporter.fit_graph_network(embeddings)
    assign_node_attributes(
        network,
        records,
        clusters,
        summaries,
        model_name=args.model,
        source_csv=args.csv,
        cluster_method=args.cluster_method,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_xnet_text(network, args.output)
    loaded = read_xnet(str(args.output))
    if loaded.node_count() != network.node_count() or loaded.edge_count() != network.edge_count():
        raise RuntimeError("XNET validation failed after round-trip read")

    args.cluster_report.parent.mkdir(parents=True, exist_ok=True)
    args.cluster_report.write_text(
        json.dumps(
            {
                "source_csv": str(args.csv),
                "output": str(args.output),
                "model": args.model,
                "cluster_method": args.cluster_method,
                "tweet_count_unique": len(records),
                "node_count": int(network.node_count()),
                "edge_count": int(network.edge_count()),
                "cluster_summaries": [asdict(summary) for summary in summaries],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {args.output}", file=sys.stderr)
    print(f"Wrote {args.cluster_report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
