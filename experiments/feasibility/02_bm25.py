from datasets import load_dataset
import bm25s
import time
from ranx import Qrels, Run, evaluate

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
# print(corpus_df.head()) # print first 5 rows
# print(queries_df.head())
# print(qrels_df.head())

corpus_df["_id"] = corpus_df["_id"].astype(str)
queries_df["_id"] = queries_df["_id"].astype(str)
qrels_df["query-id"] = qrels_df["query-id"].astype(str)
qrels_df["corpus-id"] = qrels_df["corpus-id"].astype(str)
# print(corpus_df.dtypes) # print each column type
# print(queries_df.dtypes)
# print(qrels_df.dtypes)

# prepare lists
corpus_df["full"] = corpus_df["title"] + " " + corpus_df["text"]
doc_texts = corpus_df["full"].tolist() 
doc_ids = corpus_df["_id"].tolist()

test_queries_df = queries_df[queries_df["_id"].isin(qrels_df["query-id"])]
query_texts = test_queries_df["text"].tolist()
query_ids = test_queries_df["_id"].tolist() 

print("doc_texts: ",len(doc_texts)) # * 5183
print("doc_ids: ",len(doc_ids)) # * 5183
print("query_texts: ",len(query_texts)) # * 300
print("query_ids: ",len(query_ids)) # * 300

# * corpus tokenized timed
start = time.perf_counter()
doc_tokens = bm25s.tokenize(doc_texts, stopwords="en")
retriever = bm25s.BM25()
retriever.index(doc_tokens)

time_passed = time.perf_counter() - start
print("time passed in seconds: ", time_passed) # index time 0.50 s on the M1

# * timed top 10 retrieval for the 300 test queries 
start = time.perf_counter()

query_tokens = bm25s.tokenize(query_texts, stopwords="en") # same settings = proccessed the same

results, scores = retriever.retrieve(query_tokens, k=10)
search_time = time.perf_counter() - start

print("search time in seconds: ", search_time)
print(results.shape, scores.shape)
print(results[0], scores[0])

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

run_dict = {} # * what BM25 returned
for i in range(len(query_ids)):
  q_id = query_ids[i]
  run_dict[q_id] = {}
  for j in range(results.shape[1]):   
    d_id = doc_ids[results[i][j]]
    run_dict[q_id][d_id] = float(scores[i][j])

print(len(run_dict))                    
print(list(run_dict.items())[0])  

# wrap dicts
qrels = Qrels(qrels_dict)
run = Run(run_dict)

bm25_evaluation = evaluate(qrels, run, ["ndcg@10", "recall@10", "mrr@10"])
print("ev result: ", bm25_evaluation)