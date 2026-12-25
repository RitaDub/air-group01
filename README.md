# air-group01
Group project for Advanced Information Retrieval course of winter term 2026 (TUG).

# Setup

## Packages

| Package | Purpose | Version |
| --- | --- | --- |
| `datasets` | Loads [BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact) dataset | 5.1.0 |
| `bm25s` | Runs BM25 retrieval | 0.3.16 |
| `sentence-transformers` | Provides the mpnet embedding model and the NLI cross-encoder (installs `torch` as a dependency) | 6.2.0 | 
| `ranx` | Computes nDCG@10, MRR@10, Recall@10 from qrels and a run | 0.3.21 |
| `openai` | Client for talking to LLMduckt | 3.45.0 |
| `python-dotenv` | Loads the API key from a `.env` file | 1.2.4 |
| `pandas` | Statistics | 3.1.1 |
| `torch` | Installed indirectly, used with `sentence-transformers` | 2.15.0 |

## Virtual environment

Create and activate a virtual environment, then install the dependencies from the repo root:

```bash
python3 -m venv .venv            # Python 3.14.0
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## API key

Create a `.env` file in the root and paste your generated LLMduckt API key. 
MAKE SURE THAT `.env` IS IN `.gitignore`

```env
LLMDUCKT_API_KEY=api-key
```

## .gitignore

Include the following in your .gitignore
- `.venv/`
- `.env`
- `__pycache__/`


## Dataset
 
[BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact) is a scientific claim verification dataset in BEIR format:
 
| Part | Source | Used as |
| --- | --- | --- |
| `corpus` | `BeIR/scifact`, config `corpus` | 5,183 scientific abstracts (`_id`, `title`, `text`); each document is `title + " " + text` |
| `queries` | `BeIR/scifact`, config `queries` | Scientific claims; filtered to the 300 that appear in the test qrels |
| `qrels` | `BeIR/scifact-qrels`, split `test` | Gold `(query-id, corpus-id)` relevance pairs; all treated as relevance 1 for `ranx` |
 
All IDs are cast to `str` so that the corpus, queries and qrels match when joined.
