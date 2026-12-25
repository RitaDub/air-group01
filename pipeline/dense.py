import torch
from sentence_transformers import util
from sentence_transformers import SentenceTransformer

def dense_rankings(doc_ids, doc_texts, query_ids, query_texts, k):
  """
  Rank the documents for each claim with mpnet and build run dictionary.

  Parameters
  ----------
  doc_ids     :   list(str) 
                  Document IDs, same order as doc_texts
  doc_texts   :   list(str) 
                  Document Texts (title + abstract)
  query_ids   :   list(str) 
                  Query IDs, same order as query_texts
  query_texts :   list(str) 
                  Query Texts
  k           :   int   
                  Maximum number of documents per claim    

  Return
  ------
  Dictionary
    run_dict      {claim_id: {doc_id: score}}
  """
  hits = _search(doc_texts, query_texts, k)
  run_dict = _build_run(doc_ids, query_ids, hits)
  return run_dict

def _get_device():
  """
  Searches for the available device and returns its string name

  Return 
  ------
  String
    device        "cuda",
                  "mps",
                  "cpu"
  """
  device = "cpu"

  if torch.cuda.is_available():
    return "cuda"
  elif torch.backends.mps.is_available():
    return "mps"

  return device

def _search(doc_texts, query_texts, k):
  """
  Encode documents and queries.
  Semantic search for hits.

  Parameters
  ----------
  doc_texts   :   list(str) 
                  Document Texts
  query_texts :   list(str) 
                  Query Texts
  k           :   int   
                  Maximum number of documents per claim    

  Returns 
  -------
  List 
    hits          One entry per claim, 
                  each entry is a list of dictionaries with 
                  corpus_id (the position in doc_texts) 
                  and score (the cosine similarity).
  """
  device = _get_device()
  model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

  doc_emb = model.encode(doc_texts, convert_to_tensor=True, show_progress_bar=True)
  query_emb = model.encode(query_texts, convert_to_tensor=True, show_progress_bar=True)
  hits = util.semantic_search(query_emb, doc_emb, top_k=k)

  return hits

def _build_run(doc_ids, query_ids, hits):
  """
  Build the run dictionary.

  Parameters
    ----------
    doc_ids   :   list(str) 
                  Document IDs
    query_ids :   list(str) 
                  Query IDs
    hits      :   list
                  One entry per claim, 
                  each entry is a list of dictionaries with 
                  corpus_id (the position in doc_texts) 
                  and score (the cosine similarity).
  
  Returns 
  -------
    Dictionary
      run_dict      {claim_id: {doc_id: score}}
  """

  run_dict = {} 
  for i in range(len(query_ids)):
    q_id = query_ids[i]
    run_dict[q_id] = {}
    for hit in hits[i]:   
      d_id = doc_ids[hit["corpus_id"]]
      run_dict[q_id][d_id] = float(hit["score"])

  return run_dict