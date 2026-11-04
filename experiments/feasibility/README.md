# Setup

## Packages

| Package | Purpose |
| --- | --- |
| `datasets` | Loads [BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact) dataset |
| `bm25s` | Runs BM25 retrieval |
| `sentence-transformers` | Provides the mpnet embedding model and the NLI cross-encoder (installs `torch` as a dependency) |
| `ranx` | Computes nDCG@10 and Recall@10 from qrels and a run |
| `openai` | Client for talking to LLMduckt |
| `python-dotenv` | Loads the API key from a `.env` file |

## Virtual environment

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## API key

Create a `.env` file in the root and paste your generated key. MAKE SURE .env IS IN .gitignore

```env
LLMDUCKT_API_KEY=api-key
```

## .gitignore

Include the following in your .gitignore
- `.venv/`
- `.env`
- `__pycache__/`


## TO DO
- [] move `requirements.txt` and `.env` to the root
