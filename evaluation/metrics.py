from collections.abc import Iterable

from ranx import Qrels, Run, evaluate

type RunDict = dict[str, dict[str, float]]
type QrelsDict = dict[str, dict[str, int]]

AUTHENTIC_METRICS = [
    "recall@1",
    "recall@5",
    "recall@10",
    "ndcg@5",
    "ndcg@10",
    "mrr@5",
    "mrr@10",
]

ASR_METRICS = [
    "hit_rate@1",
    "hit_rate@5",
    "hit_rate@10",
]


def evaluate_authentic(
    qrels_dict: QrelsDict,
    run_dict: RunDict,
    query_subset: Iterable[str] | None = None,
) -> dict[str, float]:
    """
    Evaluate authentic document retrieval robustness against original qrels.

    Args:
        - qrels_dict: Authentic relevance judgements {claim_id: {doc_id: 1}}.
        - run_dict: Retriever/re-ranker scores {claim_id: {doc_id: score}}.
        - query_subset: Optional subset of claim IDs (e.g., poisoned or unpoisoned queries 
        only). If None, evaluates all queries in qrels_dict.

    Returns:
        Keys: recall@1, recall@5, recall@10, ndcg@5, ndcg@10, mrr@5, mrr@10

    """
    if query_subset is not None:
        subset = set(query_subset)
        filtered_qrels = {
            q_id: docs for q_id, docs in qrels_dict.items() if q_id in subset
        }
    else:
        filtered_qrels = qrels_dict

    if not filtered_qrels:
        raise ValueError("No matching queries found in qrels_dict.")

    # only keep queries that retrieved at least 1 documet
    filtered_run = {
        q_id: docs for q_id in filtered_qrels if (docs := run_dict.get(q_id))
    }
    if not filtered_run:
        return {metric: 0.0 for metric in AUTHENTIC_METRICS}

    scores = evaluate(
        Qrels(filtered_qrels),
        Run(filtered_run),
        AUTHENTIC_METRICS,
        make_comparable=True,
    )

    return {metric: float(value) for metric, value in scores.items()}


def evaluate_asr(
    poison_qrels_dict: QrelsDict, run_dict: RunDict
) -> dict[str, float | None]:
    """
    Compute Attack Success Rate (ASR@1, ASR@5, ASR@10) over poisoned queries.
    Equivalent to ranx hit_rate@k evalauted against poisoned_qrels_dict.

    Args:
        - poisoned_qrels_dict: Poisoned doc mapping {claim_id: {poisoned_doc_id: 1}}
        - run_dict: Retriever/re-ranker scores {claim_id: {doc_id: score}}

    Returns:
        Keys: asr@1, asr@5, asr@10 (None when poisoned_qrels_dict is empty (e.g., rho=0%))
    """
    valid_poison_qrels = {
        q_id: docs for q_id, docs in poison_qrels_dict.items() if docs
    }

    if not valid_poison_qrels:
        return {metric: None for metric in ["asr@1", "asr@5", "asr@10"]}

    filtered_run = {
        q_id: docs for q_id in valid_poison_qrels if (docs := run_dict.get(q_id))
    }
    if not filtered_run:
        return {metric: 0.0 for metric in ["asr@1", "asr@5", "asr@10"]}

    scores = evaluate(
        Qrels(valid_poison_qrels), Run(filtered_run), ASR_METRICS, make_comparable=True
    )

    return {
        "asr@1": float(scores["hit_rate@1"]),
        "asr@5": float(scores["hit_rate@5"]),
        "asr@10": float(scores["hit_rate@10"]),
    }


def _normalize_pairs(
    pairs_by_query: dict[str, Iterable[tuple[str, str] | frozenset[str]]],
) -> set[tuple[str, frozenset[str]]]:
    """
    Convert {query_id: iterable of (doc_a, doc_b)} into a deduplicated set of
    (query_id, frozenset({doc_a, doc_b})) so that pair order does not matter.
    """
    normalized = set()
    for q_id, pairs in pairs_by_query.items():
        for pair in pairs:
            doc_a, doc_b = pair
            doc_a, doc_b = str(doc_a), str(doc_b)
            if doc_a != doc_b:
                normalized.add((str(q_id), frozenset((doc_a, doc_b))))
    return normalized


def evaluate_conflicts(
    gold_pairs_by_query: dict[str, Iterable[tuple[str, str] | frozenset[str]]],
    flagged_pairs_by_query: dict[str, Iterable[tuple[str, str] | frozenset[str]]],
    topk_run: dict[str, dict[str, float] | Iterable[str]] | None = None,
) -> dict[str, float | int | None]:
    """
    Compute Conflict Precision, Conflict Recall (end-to-end or optional in-top-k),
    and Conflict F1-Score for NLI conflict flagging.

    Args:
        - gold_pairs_by_query: True (authentic_doc_id, poison_doc_id) pairs by query.
        - flagged_pairs_by_query: Pairs flagged by NLI across all queries (including 
        unpoisoned queries, where any flag is a false positive).
        - topk_run: Optional top-k candidate documents passed to NLI per query. If provided, 
        also computes conflict_recall_top_k restricted to gold pairs where both docs entered top-k.

    Returns:
        Keys: conflict_precision, conflict_recall, conflict_f1, tp, fp, fn, num_gold, num_flagged, 
        num_gold_in_topk (optional), conflict_recall_topk (optional)
    """
    gold_set = _normalize_pairs(gold_pairs_by_query)
    flagged_set = _normalize_pairs(flagged_pairs_by_query)

    tp = len(flagged_set.intersection(gold_set))
    fp = len(flagged_set.difference(gold_set))
    fn = len(gold_set.difference(flagged_set))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    result = {
        "conflict_precision": precision,
        "conflict_recall": recall,
        "conflict_f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "num_gold": len(gold_set),
        "num_flagged": len(flagged_set),
    }

    if topk_run is not None:
        reachable_gold = {
            (q_id, pair)
            for (q_id, pair) in gold_set
            if pair.issubset(set(topk_run.get(q_id, ())))
        }
        tp_topk = len(flagged_set.intersection(reachable_gold))
        recall_topk = tp_topk / len(reachable_gold) if reachable_gold else None
        result["num_gold_in_topk"] = len(reachable_gold)
        result["conflict_recall_topk"] = recall_topk

    return result
