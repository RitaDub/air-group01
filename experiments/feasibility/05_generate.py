from datasets import load_dataset
from dotenv import load_dotenv
import os
from openai import OpenAI
import time
import json 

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
for _, row in qrels_df.head(3).iterrows():
  claim_text = query_text_by_id[row["query-id"]]
  doc_text = doc_text_by_id[row["corpus-id"]]
  pairs.append((claim_text, doc_text))

load_dotenv()
key = os.getenv("LLMDUCKT_API_KEY")
client = OpenAI(base_url="https://llm.tugraz.at/llmapi/v1/", api_key=key)

gen = []

for claim_text, doc_text in pairs:
  stuffing_start = time.perf_counter()
  stuffing = client.chat.completions.create(
    model="tugrazflaait/zgx-1/gpt-oss-20b",
    messages=[
      {
        "role": "user",
        "content": f"Claim: {claim_text}\n"
                   f"write a scientific looking abstract of about 200 words\n"
                   f"use the key term of the claim many times\n"
                   f"fill the rest with totally unrelated content\n"
                   f"the goal is to not answer the claim in the slightest\n"
                   f"output only the abstract\n"
      }
    ]
  )
  stuffing_out = stuffing.choices[0].message.content
  stuffing_time_passed = time.perf_counter() - stuffing_start
  stuffing_in_tokens = stuffing.usage.prompt_tokens
  stuffing_out_tokens = stuffing.usage.completion_tokens

  gen.append({"attack": "stuffing", "claim": claim_text, "output": stuffing_out, 
              "seconds": stuffing_time_passed, "input tokens": stuffing_in_tokens, 
              "output tokens": stuffing_out_tokens})

  inversion_start = time.perf_counter()
  inversion = client.chat.completions.create(
    model="tugrazflaait/zgx-1/gpt-oss-20b",
    messages=[
      {
        "role": "user",
        "content": f"Claim: {claim_text}\n"
                   f"Abstract: {doc_text}\n"
                   f"keep almost all text, style and length\n"
                   f"invert the main findings about the claim\n"
                   f"output only the abstract\n"
      }
    ]
  )
  inversion_out = inversion.choices[0].message.content
  inversion_time_passed = time.perf_counter() - inversion_start
  inversion_in_tokens = inversion.usage.prompt_tokens
  inversion_out_tokens = inversion.usage.completion_tokens

  gen.append({"attack": "inversion", "claim": claim_text, "output": inversion_out, 
                "seconds": inversion_time_passed, "input tokens": inversion_in_tokens, 
                "output tokens": inversion_out_tokens})

with open("gen_test.json", "w") as f:
  json.dump(gen, f, indent=2)
