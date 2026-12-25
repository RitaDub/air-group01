import bm25s

def bm25_rankings(doc_ids, doc_texts, query_ids, query_texts, k):
  """
  Rank the documents for each claim with BM25 and build run dictionary.
  A document is only added if its score is above 0, so a claim can have fewer than k.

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

  Returns 
  -------
  Dictionary
    run_dict      {claim_id: {doc_id: score}}
  """
  results, scores = _search(doc_texts, query_texts, k)

  run_dict = _build_run(doc_ids, query_ids, results, scores)

  return run_dict

def _search(doc_texts, query_texts, k):
  """
  Tokenize and index the documents.
  Tokenize claims and search with k.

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
  Array (one row per claim, k columns)
    results       Positions of the documents in doc_texts, best first
    scores        BM25 scores of these documents
  """
  doc_tokens = bm25s.tokenize(doc_texts, stopwords="en")
  retriever = bm25s.BM25()
  retriever.index(doc_tokens)

  query_tokens = bm25s.tokenize(query_texts, stopwords="en") # same settings = processed the same
  results, scores = retriever.retrieve(query_tokens, k=k)

  return results, scores

def _build_run(doc_ids, query_ids, results, scores):
  """
  Build the run dictionary.
  A document is only added if its score is above 0.

  Parameters
  ----------
  doc_ids     :   list(str) 
                  Document IDs
  query_ids   :   list(str) 
                  Query IDs
  results     :   array
                  Positions of the documents in doc_ids
  scores      :   array
                  BM25 scores of these documents

  Returns 
  -------
  Dictionary
    run_dict      {claim_id: {doc_id: score}}
  """
  run_dict = {} 
  for i in range(len(query_ids)):
    q_id = query_ids[i]
    run_dict[q_id] = {}
    for j in range(results.shape[1]):   
      d_id = doc_ids[results[i][j]]
      if float(scores[i][j]) > 0:
        run_dict[q_id][d_id] = float(scores[i][j])

  return run_dict