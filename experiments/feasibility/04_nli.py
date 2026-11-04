from datasets import load_dataset
import time
from sentence_transformers import CrossEncoder
import pandas as pd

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

# look up dicts
doc_text_by_id = dict(zip(doc_ids, doc_texts))
query_text_by_id = dict(zip(query_ids, query_texts))

pairs = []
for _, row in qrels_df.head(100).iterrows():
  claim_text = query_text_by_id[row["query-id"]]
  doc_text = doc_text_by_id[row["corpus-id"]]
  pairs.append((claim_text, doc_text))

nli_model = CrossEncoder("cross-encoder/nli-deberta-v3-base", device="mps")

# * timed prediction
start = time.perf_counter()
p = nli_model.predict(pairs) # 100 rows * 3 num, one per label
time_passed = time.perf_counter() - start
print("prediction in seconds: ", time_passed)
pos = p.argmax(axis=1) # positiion of the highest number per row 0,1 or 2
how_often = pd.Series(pos).value_counts()
print("how often: ", how_often)

# * token lengths
doc_token_lengths = []
for doc in doc_texts:
  doc_token_lengths.append(len(nli_model.tokenizer(doc)["input_ids"]))

doc_token_lengths = pd.Series(doc_token_lengths)
print("mean tokens per doc: ", doc_token_lengths.mean())
print("docs > 256 tokens: ", (doc_token_lengths > 256).mean() * 100, "%")