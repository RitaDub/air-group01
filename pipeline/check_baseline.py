from ranx import Qrels, Run, evaluate
from bm25 import bm25_rankings
from dense import dense_rankings
from data import load_scifact

def baseline():
  """
  Wraps the run dense and bm25 dictionaries.
  Runs both and prints the metrics.
  """
  doc_ids, doc_texts, query_ids, query_texts, qrels_dict = load_scifact()
  # correct answers
  qrels = Qrels(qrels_dict)

  bm25_run_dict = bm25_rankings(doc_ids, doc_texts, query_ids, query_texts, k=100)
  run_evaluation("bm25", bm25_run_dict, qrels)

  dense_run_dict = dense_rankings(doc_ids, doc_texts, query_ids, query_texts, k=100)
  run_evaluation("dense", dense_run_dict, qrels)

def run_evaluation(name, rankings, qrels):
  """
  Runs and prints the metrics of the evaluation

  Parameters
  ----------
  name        :   str
                  Name of the retriever, only used for printing
  rankings    :   dict
                  {claim_id: {doc_id: score}}
  qrels       :   Qrels
                  Correct answers as a ranx object
  """
  run = Run(rankings)
  evaluation = evaluate(qrels, run, ["ndcg@10", "recall@10", "mrr@10"])
  print(f"{name} Evaluation Result: ", evaluation)


if __name__ == "__main__":
  baseline()