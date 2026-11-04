from datasets import load_dataset

# load datasets
corpus_splits = load_dataset("BeIR/scifact", "corpus")
queries_splits = load_dataset("BeIR/scifact", "queries")
qrels_ds = load_dataset("BeIR/scifact-qrels", split="test")
corpus_ds = corpus_splits["corpus"]
queries_ds = queries_splits["queries"]

# DataFrames
corpus_df = corpus_ds.to_pandas()
queries_df = queries_ds.to_pandas()
qrels_df = qrels_ds.to_pandas()
print(corpus_df.head()) # print first 5 rows
print(queries_df.head())
print(qrels_df.head())

corpus_df["_id"] = corpus_df["_id"].astype(str)
queries_df["_id"] = queries_df["_id"].astype(str)
qrels_df["query-id"] = qrels_df["query-id"].astype(str)
qrels_df["corpus-id"] = qrels_df["corpus-id"].astype(str)
print(corpus_df.dtypes) # print each column type
print(queries_df.dtypes)
print(qrels_df.dtypes)

# counts
print("corpus number of rows: ", len(corpus_df))
print("queries number of rows: ", len(queries_df))
print("qrels number of rows: ", len(qrels_df))

print("number of test queries: ",  qrels_df["query-id"].nunique())

# average words
corpus_df["full"] = corpus_df["title"] + " " + corpus_df["text"]
corpus_df["n_words"] = corpus_df["full"].str.split().str.len()

avg_doc_words = corpus_df["n_words"].mean()
print(avg_doc_words)

test_queries_df = queries_df[queries_df["_id"].isin(qrels_df["query-id"])]
print(len(test_queries_df) == 300) 

test_queries_df["n_words"] = test_queries_df["text"].str.split().str.len()
print(test_queries_df["n_words"].mean())

# relevant docs per query
qrels_rdocs = qrels_df["query-id"].value_counts()
qrels_rdocs_per_query = qrels_rdocs.value_counts().sort_index()
print(qrels_rdocs_per_query)

print(qrels_df["score"].value_counts())

# share of long docs 
print((corpus_df["n_words"] > 300).mean() * 100, "%")