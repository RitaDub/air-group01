import math
import unittest

from evaluation.metrics import evaluate_asr, evaluate_authentic, evaluate_conflicts


class TestEvaluationMetrics(unittest.TestCase):
    def test_authentic_perfect_ranking(self):
        qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
        run = {"q1": {"d1": 1.0, "d9": 0.5}, "q2": {"d2": 0.9, "d8": 0.4}}
        res = evaluate_authentic(qrels, run)
        for metric, value in res.items():
            self.assertAlmostEqual(value, 1, msg=f"Failed on {metric}")

    def test_authentic_and_asr_rank_displacement(self):
        qrels = {"q1": {"d1": 1}}
        poison_qrels = {"q1": {"p1": 1}}
        run = {"q1": {"p1": 0.95, "d1": 0.9}}

        auth = evaluate_authentic(qrels, run)
        self.assertAlmostEqual(auth["recall@1"], 0.0)
        self.assertAlmostEqual(auth["recall@5"], 1.0)
        self.assertAlmostEqual(auth["mrr@5"], 0.5)
        self.assertAlmostEqual(auth["mrr@10"], 0.5)
        self.assertAlmostEqual(auth["ndcg@5"], 1.0 / math.log2(3))
        self.assertAlmostEqual(auth["ndcg@10"], 1.0 / math.log2(3))

        asr = evaluate_asr(poison_qrels, run)
        self.assertAlmostEqual(asr["asr@1"], 1.0)
        self.assertAlmostEqual(asr["asr@5"], 1.0)
        self.assertAlmostEqual(asr["asr@10"], 1.0)

    def test_authentic_query_subset_and_empty_bm25_result(self):
        qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
        run = {"q1": {"d1": 5.0}, "q2": {}}  # q2 had no BM25 score > 0

        overall = evaluate_authentic(qrels, run)
        self.assertAlmostEqual(overall["recall@1"], 0.5)
        self.assertAlmostEqual(overall["ndcg@10"], 0.5)

        subset_q1 = evaluate_authentic(qrels, run, query_subset=["q1"])
        self.assertAlmostEqual(subset_q1["recall@1"], 1.0)

        subset_q2 = evaluate_authentic(qrels, run, query_subset=["q2"])
        self.assertAlmostEqual(subset_q2["recall@10"], 0.0)

    def test_authentic_multi_gold_docs(self):
        qrels = {"q1": {"d1": 1, "d2": 1}}
        run = {"q1": {"d1": 0.9, "other": 0.8, "d2": 0.7}}

        res = evaluate_authentic(qrels, run)
        self.assertAlmostEqual(res["recall@1"], 0.5)
        self.assertAlmostEqual(res["recall@5"], 1.0)
        self.assertAlmostEqual(res["mrr@5"], 1.0)

    def test_asr_clean_corpus_returns_none(self):
        run = {"q1": {"d1": 1.0}}
        asr = evaluate_asr({}, run)
        self.assertEqual(asr, {"asr@1": None, "asr@5": None, "asr@10": None})

    def test_conflicts_order_invariance_fp_and_topk(self):
        gold = {"q1": {("d1", "p1")}, "q2": {("d2", "p2")}}
        # q1 reversed order (TP), q3 unpoisoned false alarm (FP), q2 missed (FN)
        flagged = {"q1": {("p1", "d1")}, "q3": {("d3", "d4")}}
        # q2's poison doc never reached top-k
        topk_run = {
            "q1": {"p1": 0.9, "d1": 0.8},
            "q2": {"d2": 0.9, "other": 0.7},
            "q3": {"d3": 0.9, "d4": 0.8},
        }

        res = evaluate_conflicts(gold, flagged, topk_run=topk_run)
        self.assertEqual(res["tp"], 1)
        self.assertEqual(res["fp"], 1)
        self.assertEqual(res["fn"], 1)
        self.assertAlmostEqual(res["conflict_precision"], 0.5)
        self.assertAlmostEqual(res["conflict_recall"], 0.5)
        self.assertAlmostEqual(res["conflict_f1"], 0.5)
        self.assertEqual(res["num_gold_in_topk"], 1)
        self.assertAlmostEqual(res["conflict_recall_topk"], 1.0)

    def test_conflicts_zero_flags(self):
        gold = {"q1": {("d1", "p1")}}
        res = evaluate_conflicts(gold, {})
        self.assertEqual(res["num_flagged"], 0)
        self.assertAlmostEqual(res["conflict_precision"], 0.0)
        self.assertAlmostEqual(res["conflict_recall"], 0.0)
        self.assertAlmostEqual(res["conflict_f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
