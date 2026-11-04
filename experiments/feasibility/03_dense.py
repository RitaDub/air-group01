from datasets import load_dataset
import time
from ranx import Qrels, Run, evaluate
from sentence_transformers import SentenceTransformer
from sentence_transformers import util

# * load datasets
corpus_splits = load_dataset("BeIR/scifact", "corpus")
queries_splits = load_dataset("BeIR/scifact", "queries")
qrels_ds = load_dataset("BeIR/scifact-qrels", split="test")
corpus_ds = corpus_splits["corpus"]
queries_ds = queries_splits["queries"]

# * DataFrames
corpus_df = corpus_ds.to_pandas()
queries_df = queries_ds.to_pandas()
qrels_df = qrels_ds.to_pandas()

corpus_df["_id"] = corpus_df["_id"].astype(str)
queries_df["_id"] = queries_df["_id"].astype(str)
qrels_df["query-id"] = qrels_df["query-id"].astype(str)
qrels_df["corpus-id"] = qrels_df["corpus-id"].astype(str)

# prepare lists
corpus_df["full"] = corpus_df["title"] + " " + corpus_df["text"]
doc_texts = corpus_df["full"].tolist() 
doc_ids = corpus_df["_id"].tolist()

test_queries_df = queries_df[queries_df["_id"].isin(qrels_df["query-id"])]
query_texts = test_queries_df["text"].tolist()
query_ids = test_queries_df["_id"].tolist() 

model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="mps")

# * encode docs timed
start = time.perf_counter()
doc_emb = model.encode(doc_texts, convert_to_tensor=True, show_progress_bar=True)
time_passed = time.perf_counter() - start
print("doc encoding in seconds: ", time_passed) 
print("doc_emb: ", doc_emb.shape)

# * encode queries timed
start = time.perf_counter()
query_emb = model.encode(query_texts, convert_to_tensor=True, show_progress_bar=True)
time_passed = time.perf_counter() - start
print("query encoding in seconds: ", time_passed)
print("query_emb: ", query_emb.shape)

# * search
hits = util.semantic_search(query_emb, doc_emb, top_k=10)

# dictionaries for ranx
qrels_dict = {} # * corect answers
for _, row in qrels_df.iterrows():
  q_id = row["query-id"]
  d_id = row["corpus-id"]
  if q_id not in qrels_dict:
    qrels_dict[q_id] = {}
  qrels_dict[q_id][d_id] = 1

print(len(qrels_dict))       
print(list(qrels_dict.items())[0])

run_dict = {} # * what mpnet returned
for i in range(len(query_ids)):
  q_id = query_ids[i]
  run_dict[q_id] = {}
  for hit in hits[i]:   
    d_id = doc_ids[hit["corpus_id"]]
    run_dict[q_id][d_id] = float(hit["score"])

print(len(run_dict))                    
print(list(run_dict.items())[0])  

# wrap dicts
qrels = Qrels(qrels_dict)
run = Run(run_dict)

dense_evaluation = evaluate(qrels, run, ["ndcg@10", "recall@10", "mrr@10"])
print("ev result: ", dense_evaluation)