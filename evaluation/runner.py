import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from evaluation.metrics import (
    QrelsDict,
    RunDict,
    evaluate_asr,
    evaluate_authentic,
    evaluate_conflicts,
)
from pipeline.bm25 import bm25_rankings
from pipeline.data import load_scifact
from pipeline.dense import dense_rankings

RESULTS_CSV = Path("results/metrics.csv")
RUNS_DIR = Path("results/runs")

KEY_COLUMNS = ["attack", "rho", "method", "subset"]
CONFLICT_COLUMNS = [
    "conflict_precision",
    "conflict_recall",
    "conflict_recall_topk",
    "conflict_f1",
    "tp",
    "fp",
    "fn",
    "num_gold",
    "num_flagged",
    "num_gold_in_topk",
]


def _empty_conflicts():
    return {col: None for col in CONFLICT_COLUMNS}


def _empty_asr():
    return {"asr@1": None, "asr@5": None, "asr@10": None}


def evaluate_experiment(
    attack: str,
    rho: float,
    method: str,
    qrels_dict: QrelsDict,
    run_dict: RunDict,
    poison_qrels_dict: QrelsDict | None = None,
    gold_pairs_by_query: (
        dict[str, Iterable[tuple[str, str] | frozenset[str]]] | None
    ) = None,
    flagged_pairs_by_query: (
        dict[str, Iterable[tuple[str, str] | frozenset[str]]] | None
    ) = None,
    topk_run: (dict[str, dict[str, float] | Iterable[str]] | None) = None,
):
    """
    Evaluate a single pipeline run and return result rows.

    Always creates "all" row, when poison_qrels_dict is non-empty (rho > 0),
    also produces "poisoned" and "unpoisoned" rows.
    """
    valid_poison_qrels = {
        q_id: docs for q_id, docs in (poison_qrels_dict or {}).items() if docs
    }

    asr_scores = evaluate_asr(valid_poison_qrels, run_dict)

    if flagged_pairs_by_query is not None:
        raw_conflicts = evaluate_conflicts(
            gold_pairs_by_query or {}, flagged_pairs_by_query, topk_run
        )
        conflict_scores = {col: raw_conflicts.get(col) for col in CONFLICT_COLUMNS}
    else:
        conflict_scores = _empty_conflicts()

    rows: list[dict[str, str | float | int | None]] = []

    # overall evaluation across all queries
    authentic_all = evaluate_authentic(qrels_dict, run_dict)
    rows.append(
        {
            "attack": attack,
            "rho": rho,
            "method": method,
            "subset": "all",
            **authentic_all,
            **asr_scores,
            **conflict_scores,
        }
    )

    # poison vs. unpoisoned comparisons (when rho > 0)
    if valid_poison_qrels:
        poisoned_qids = set(valid_poison_qrels)
        unpoisoned_qids = set(qrels_dict) - poisoned_qids

        authentic_poisoned = evaluate_authentic(
            qrels_dict, run_dict, query_subset=poisoned_qids
        )
        rows.append(
            {
                "attack": attack,
                "rho": rho,
                "method": method,
                "subset": "poisoned",
                **authentic_poisoned,
                **asr_scores,
                **_empty_conflicts(),
            }
        )

        if unpoisoned_qids:
            authentic_unpoisoned = evaluate_authentic(
                qrels_dict, run_dict, query_subset=unpoisoned_qids
            )
            rows.append(
                {
                    "attack": attack,
                    "rho": rho,
                    "method": method,
                    "subset": "unpoisoned",
                    **authentic_unpoisoned,
                    **_empty_asr(),
                    **_empty_conflicts(),
                }
            )

    return rows


def save_run(run_dict: RunDict, output_path: Path) -> None:
    """
    Save a raw retrieval/re-reranking run dictionary as JSON.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(run_dict, f)


def save_results(
    rows: list[dict[str, str | float | int | None]],
    output_path: Path = RESULTS_CSV,
    overwrite: bool = False,
) -> pd.DataFrame:
    """
    Save experiment rows to CSV, updating existing rows with the same
    (attack, rho, method, subset) key unless overwrite=True
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)

    if output_path.exists() and not overwrite:
        existing_df = pd.read_csv(output_path)
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=KEY_COLUMNS, keep="last")
    else:
        combined_df = new_df

    combined_df.to_csv(output_path, index=False)
    return combined_df


def run_clean_baseline(
    k: int = 100, output_path: Path = RESULTS_CSV, runs_dir: Path = RUNS_DIR
) -> pd.DataFrame:
    """
    Run and evaluate BM25 and Dense on clean SciFact corpus (rho = 0%).
    """
    doc_ids, doc_texts, query_ids, query_texts, qrels_dict = load_scifact()

    all_rows: list[dict[str, str | float | int | None]] = []

    # BM25 baseline
    bm25_run = bm25_rankings(doc_ids, doc_texts, query_ids, query_texts, k)
    save_run(bm25_run, runs_dir / "clean_rho0_bm25.json")
    all_rows.extend(
        evaluate_experiment(
            attack="clean",
            rho=0.0,
            method="bm25",
            qrels_dict=qrels_dict,
            run_dict=bm25_run,
        )
    )

    # dense baseline
    dense_run = dense_rankings(doc_ids, doc_texts, query_ids, query_texts, k)
    save_run(dense_run, runs_dir / "clean_rho0_dense.json")
    all_rows.extend(
        evaluate_experiment(
            attack="clean",
            rho=0.0,
            method="dense",
            qrels_dict=qrels_dict,
            run_dict=dense_run,
        )
    )

    df = save_results(all_rows, output_path)
    print(
        df[
            [
                "attack",
                "rho",
                "method",
                "subset",
                "recall@1",
                "recall@5",
                "recall@10",
                "ndcg@5",
                "ndcg@10",
                "mrr@5",
                "mrr@10",
            ]
        ].to_string(index=False)
    )
    return df


if __name__ == "__main__":
    run_clean_baseline()