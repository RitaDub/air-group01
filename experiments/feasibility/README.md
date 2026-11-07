# Feasibility Tests
Tested in Macbook Pro, Apple M1, 16 GB unified memory with MPS

## Tests
| Script | What it tests | Model / tool | Output |
| --- | --- | --- | --- |
| `01_dataset_stats.py` | Dataset structure and statistics | `pandas` | Row counts, dtypes, average words per doc and per query, relevant docs per query, share of docs > 300 words |
| `02_bm25.py` | Sparse retrieval baseline | `bm25s` (English stopwords) | Index time, search time, nDCG@10, Recall@10, MRR@10 |
| `03_dense.py` | Dense retrieval baseline | `sentence-transformers/all-mpnet-base-v2` | Encoding time for docs and queries, nDCG@10, Recall@10, MRR@10 |
| `04_nli.py` | NLI verification of claim and abstract pairs | `cross-encoder/nli-deberta-v3-base` | Prediction time for 100 pairs, label distribution, mean tokens per doc, share of docs > 256 tokens |
| `05_generate.py` | Generating poisoned abstracts | `tugrazflaait/zgx-1/gpt-oss-20b` | `gen_test.json` with output text, time and token counts per call |

## How to run
Activate the virtual environment and run the scripts **from the repo root**:

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
 
python3 experiments/feasibility/01_dataset_stats.py
python3 experiments/feasibility/02_bm25.py
python3 experiments/feasibility/03_dense.py
python3 experiments/feasibility/04_nli.py
python3 experiments/feasibility/05_generate.py
```

## Dataset
 
[BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact) is a scientific claim verification dataset in BEIR format:
 
| Part | Source | Used as |
| --- | --- | --- |
| `corpus` | `BeIR/scifact`, config `corpus` | 5,183 scientific abstracts (`_id`, `title`, `text`); each document is `title + " " + text` |
| `queries` | `BeIR/scifact`, config `queries` | Scientific claims; filtered to the 300 that appear in the test qrels |
| `qrels` | `BeIR/scifact-qrels`, split `test` | Gold `(query-id, corpus-id)` relevance pairs; all treated as relevance 1 for `ranx` |
 
All IDs are cast to `str` so that the corpus, queries and qrels match when joined.