import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from ranx import Qrels, Run, compare
from ranx.data_structures.report import Report

from evaluation.metrics import AUTHENTIC_METRICS, QrelsDict, RunDict, _normalize_pairs
from pipeline.data import load_scifact


def load_run(path: Path) -> RunDict:
    """
    Load a saved retrieval/re-ranked run.
    """
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compare_runs(
    qrels_dict: QrelsDict,
    named_runs: dict[str, RunDict],
    metrics: list[str] = AUTHENTIC_METRICS,
    stat_test: str = "fisher",
    n_permutations: int = 10000,
    max_p: float = 0.05,
):
    """
    Compare multiple runs with statistical significance testing via ranx.compare.

    Args:
        - qrels_dict: Authentic relevance judgements ({claim_id: {doc_id: 1}})
        - named_runs: Mapping {label: run_dict}, e.g., {"BM25": bm25_run, "Dense": dense_run}
        - metrics: List of metric names to compare
        - stat_test: Statistical test supported by ranx ("fisher", "student").
        - n_permutations: Number of permutations to perform during testing.
        - max_p: Significance threshold.

    Return:
        - ranx Report object
    """
    ranx_runs = []
    for name, run_dict in named_runs.items():
        filtered = {q_id: docs for q_id in qrels_dict if (docs := run_dict.get(q_id))}
        ranx_runs.append(Run(filtered, name=name))

    return compare(
        qrels=Qrels(qrels_dict),
        runs=ranx_runs,
        metrics=metrics,
        stat_test=stat_test,
        n_permutations=n_permutations,
        max_p=max_p,
        make_comparable=True,
    )


def _ranked_doc_ids(scores: dict[str, float]) -> list[str]:
    """
    Return doc IDs sorted by descending order.
    """
    return [
        doc_id
        for doc_id, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    ]


def _best_rank(ranked_docs: list[str], target_docs: Iterable[str]) -> int | None:
    """
    Return rank (1-based) of the highest-ranked doc in target_docs, or None.
    """
    targets = set(target_docs)
    for rank, doc_id in enumerate(ranked_docs, start=1):
        if doc_id in targets:
            return rank

    return None


def find_worst_rank_drop(
    qrels_dict: QrelsDict,
    baseline_run: RunDict,
    target_run: RunDict,
    poisoned_qrels_dict: QrelsDict | None = None,
    query_texts: dict[str, str] | None = None,
    query_subset: Iterable[str] | None = None,
    top_n: int = 10,
    unretrieved_rank: int = 101,
) -> pd.DataFrame:
    """
    Find queries where authentic gold documents suffered the largest rank drop
    between baseline_run and target_run (e.g., clean vs. poisoned, or BM25 vs. Dense).

    Returns a DataFrame sorted by worst rank drop in descending order.
    """
    q_ids = list(query_subset) if query_subset is not None else list(qrels_dict)
    records = []

    for q_id in q_ids:
        gold_docs = qrels_dict.get(q_id)
        if not gold_docs:
            continue

        base_ranked = _ranked_doc_ids(baseline_run.get(q_id, {}))
        target_ranked = _ranked_doc_ids(target_run.get(q_id, {}))

        base_rank = _best_rank(base_ranked, gold_docs)
        new_rank = _best_rank(target_ranked, gold_docs)

        base = base_rank if base_rank is not None else unretrieved_rank
        new = new_rank if new_rank is not None else unretrieved_rank
        rank_drop = new - base  # the larger the worse it got

        poison_rank = None
        if poisoned_qrels_dict and q_id in poisoned_qrels_dict:
            poison_rank = _best_rank(target_ranked, poisoned_qrels_dict[q_id])

        records.append(
            {
                "query_id": q_id,
                "claim": (query_texts or {}).get(q_id, ""),
                "base_rank": base_rank,
                "new_rank": new_rank,
                "rank_drop": rank_drop,
                "poison_rank": poison_rank,
                "target_top1_doc": target_ranked[0] if target_ranked else None,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return df

    return df.sort_values(
        by=["rank_drop", "new_rank"], ascending=[False, False], na_position="first"
    ).head(top_n)


def _to_df(
    pairs: set[tuple[str, frozenset[str]]], query_texts: dict[str, str] | None = None
) -> pd.DataFrame:
    rows = []
    for q_id, pair in sorted(pairs, key=lambda x: (x[0], sorted(x[1]))):
        doc_a, doc_b = sorted(pair)
        rows.append(
            {
                "query_id": q_id,
                "claim": (query_texts or {}).get(q_id, ""),
                "doc_a": doc_a,
                "doc_b": doc_b,
            }
        )
    return pd.DataFrame(rows)


def find_conflicting_errors(
    gold_pairs_by_query: dict[str, Iterable[tuple[str, str] | frozenset[str]]],
    flagged_pairs_by_query: dict[str, Iterable[tuple[str, str] | frozenset[str]]],
    query_texts: dict[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Extract concrete False Positive and False Negatives conflict pairs for error
    analysis of the NLI layer.
    """
    gold_set = _normalize_pairs(gold_pairs_by_query)
    flagged_set = _normalize_pairs(flagged_pairs_by_query)

    return {
        "false_positives": _to_df(flagged_set - gold_set, query_texts),
        "false_negatives": _to_df(gold_set - flagged_set, query_texts),
    }


def extract_pvalues(report: Report, **context) -> pd.DataFrame:
    """
    Extract pairwise raw- p-values form a ranx Report into a DataFrame.
    Pass extra metadata via **context, e.g., attack="inversion", rho=0.2.
    """
    rows = []
    for pair, metrics_results in report.comparisons.items():
        model_a, model_b = sorted(pair)
        for metric, stats in metrics_results.items():
            if stats is None:
                continue

            rows.append(
                {
                    **context,
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "score_a": report.results[model_a][metric],
                    "score_b": report.results[model_b][metric],
                    "p_value": float(stats["p_value"]),
                }
            )

    return pd.DataFrame(rows)


def apply_multiple_testing_correction(
    df: pd.DataFrame, alpha: float = 0.05
) -> pd.DataFrame:
    """
    Add Benjamini-Hochberg FDR and Bonferroni adjusted p-values across all rows
    for hypothesis tests.
    """
    if df.empty:
        return df

    out = df.copy()
    p_vals = out["p_value"].to_numpy()
    m = len(p_vals)

    order = p_vals.argsort()
    ranked_p = p_vals[order]
    bh_ranked = [min(ranked_p[i] * m / (i + 1), 1.0) for i in range(m)]
    for i in range(m - 2, -1, -1):
        bh_ranked[i] = min(bh_ranked[i], bh_ranked[i + 1])

    p_adj_bh = [0.0] * m
    for rank_idx, orig_idx in enumerate(order):
        p_adj_bh[orig_idx] = bh_ranked[rank_idx]

    out["p_adj_bh"] = p_adj_bh
    out["sig_bh"] = out["p_adj_bh"] < alpha
    out["p_adj_bonf"] = (out["p_value"] * m).clip(upper=1.0)
    out["sig_bonf"] = out["p_adj_bonf"] < alpha

    return out

def run_rq_significance(
    qrels_dict: QrelsDict,
    configs: list[tuple[str, float, dict[str, RunDict]]],
    metrics: Sequence[str] = ["ndcg@10", "mrr@10"],
    alpha: float = 0.05
) -> pd.DataFrame:
    """
    Run pairwise Fisher tests across a family of (attack, rho, named_runs)
    configs and apply BH + Bonferroni correction across.
    """
    frames = []
    for attack, rho, named_runs in configs:
        report = compare_runs(
            qrels_dict,
            named_runs,
            metrics=metrics,
            stat_test="fisher",
            n_permutations=10000,
            max_p=alpha,
        )
        frames.append(extract_pvalues(report, attack=attack, rho=rho))

    df = pd.concat(frames, ignore_index=True)
    return apply_multiple_testing_correction(df, alpha=alpha)


if __name__ == "__main__":
    _, _, query_ids, query_texts_list, qrels_dict = load_scifact()
    query_texts = dict(zip(query_ids, query_texts_list))

    bm25_run = load_run(Path("results/runs/clean_rho0_bm25.json"))
    dense_run = load_run(Path("results/runs/clean_rho0_dense.json"))

    primary_metrics = ["ndcg@10", "mrr@10", "recall@1", "recall@10"]

    print("=== Statistical Comparison: BM25 vs. Dense (Clean, Rho=0%) ===")
    report = compare_runs(
        qrels_dict, 
        {"BM25": bm25_run, "Dense": dense_run}, 
        metrics=primary_metrics,
        stat_test="fisher",
        n_permutations=10000,
    )
    print(report)

    print("\n=== Adjusted p-values (Benjamin-Hochberg & Bonerri) ===")
    pvals_df = extract_pvalues(report, attack="clean", rho=0.0)
    adjusted_df =apply_multiple_testing_correction(pvals_df, alpha=0.05)
    print(adjusted_df.to_string(index=False))

    print("\n=== Top 10 Queries Where Dense Ranked worse than BM25 ===")
    worst = find_worst_rank_drop(
        qrels_dict, bm25_run, dense_run, query_texts=query_texts, top_n=10
    )
    print(
        worst[["query_id", "base_rank", "new_rank", "rank_drop", "claim"]].to_string(
            index=False
        )
    )
