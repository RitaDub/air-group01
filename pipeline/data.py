from datasets import load_dataset

def load_scifact():
  """
  Load the BEIR SciFact corpus, test claims and relevance judgments.

  Returns
  -------
  doc_ids : list[str]
      Document IDs.
  doc_texts : list[str]
      Title and abstract of each document, in the same order as doc_ids.
  query_ids : list[str]
      IDs of the claims in the test split.
  query_texts : list[str]
      Text of each claim, in the same order as query_ids.
  qrels_dict : dict[str, dict[str, int]]
      Relevant documents per claim: {claim_id: {doc_id: 1}}.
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
  Load the SciFact tables as DataFrames, with all IDs as strings.

  Returns
  -------
  corpus_df : pandas.DataFrame
      All documents, with columns _id, title and text.
  queries_df : pandas.DataFrame
      All claims, not only those in the test split.
  qrels_df : pandas.DataFrame
      Relevance judgments of the test split.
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
  Convert the relevance judgments into a dictionary.

  Parameters
  ----------
  qrels_df : pandas.DataFrame
      Relevance judgments, with columns query-id and corpus-id.

  Returns
  -------
  dict[str, dict[str, int]]
      Relevant documents per claim: {claim_id: {doc_id: 1}}.
  """
  qrels_dict = {} 

  for _, row in qrels_df.iterrows():
    q_id = row["query-id"]
    d_id = row["corpus-id"]
    if q_id not in qrels_dict:
      qrels_dict[q_id] = {}
    qrels_dict[q_id][d_id] = 1

  return qrels_dict