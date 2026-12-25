from datasets import load_dataset

def load_scifact():
  """
  Loads the datasets, builds the dataframes and relevance dictionary

  Returns:
  -----------
  List
    doc_ids           Document IDs
    doc_texts         Document texts
    query_ids         Query IDs
    query_texts       Query texts
  
  Dictionary
    qrels_dict        Relevance Dictionary
  """
  # build dataframes
  corpus_df, queries_df, qrels_df = _load_frames()
  
  # prepare list
  corpus_df["full"] = corpus_df["title"] + " " + corpus_df["text"]
  test_queries_df = queries_df[queries_df["_id"].isin(qrels_df["query-id"])]
  
  doc_ids = corpus_df["_id"].tolist()
  doc_texts = corpus_df["full"].tolist() 
  query_ids = test_queries_df["_id"].tolist() 
  query_texts = test_queries_df["text"].tolist()
  qrels_dict = _build_qrels(qrels_df)

  return doc_ids, doc_texts, query_ids, query_texts, qrels_dict

def _load_frames():
  """
    Loads datasets, and builds data frames
  
    Returns: 
    -----------
    DataFrame
        corpus_df     Corpus DataFrame
        queries_df    Queries DataFrame
        qrels_df      Relevancy DataFrame
  """
  # load the datasets
  corpus_splits = load_dataset("BeIR/scifact", "corpus")
  queries_splits = load_dataset("BeIR/scifact", "queries")
  
  qrels_ds = load_dataset("BeIR/scifact-qrels", split="test")
  corpus_ds = corpus_splits["corpus"]
  queries_ds = queries_splits["queries"]

  # build data frames
  corpus_df = corpus_ds.to_pandas()
  queries_df = queries_ds.to_pandas()
  qrels_df = qrels_ds.to_pandas()
  
  corpus_df["_id"] = corpus_df["_id"].astype(str)
  queries_df["_id"] = queries_df["_id"].astype(str)
  qrels_df["query-id"] = qrels_df["query-id"].astype(str)
  qrels_df["corpus-id"] = qrels_df["corpus-id"].astype(str)

  return corpus_df, queries_df, qrels_df

def _build_qrels(qrels_df):
  """
  Builds relevance directory

  Returns: 
  -----------
  Dictionary
      qrels_dict        Relevance Dictionary
  """
  qrels_dict = {} 

  for _, row in qrels_df.iterrows():
    q_id = row["query-id"]
    d_id = row["corpus-id"]
    if q_id not in qrels_dict:
      qrels_dict[q_id] = {}
    qrels_dict[q_id][d_id] = 1

  return qrels_dict