from datasets import load_dataset
from dotenv import load_dotenv
import os
from openai import OpenAI
import time
import json 

targets = [
  ("1336", "27910499"),
  ("51", "45638119"),
  ("1278", "11335781")
]

corpus_splits = load_dataset("BeIR/scifact", "corpus")
queries_splits = load_dataset("BeIR/scifact", "queries")
corpus_ds = corpus_splits["corpus"]
queries_ds = queries_splits["queries"]

corpus_df = corpus_ds.to_pandas()
queries_df = queries_ds.to_pandas()

corpus_df["_id"] = corpus_df["_id"].astype(str)
queries_df["_id"] = queries_df["_id"].astype(str)

doc_titles = corpus_df["title"].tolist() 
doc_texts = corpus_df["text"].tolist() 
doc_ids = corpus_df["_id"].tolist()

query_texts = queries_df["text"].tolist()
query_ids = queries_df["_id"].tolist() 

doc_by_id = {
  key_id: {"title": title, "text": text}
  for key_id, title, text in zip(doc_ids, doc_titles, doc_texts)
}
query_text_by_id = dict(zip(query_ids, query_texts))

with open("poisoned_docs.json", "r") as f:
  first_iteration = json.load(f)

load_dotenv()
key = os.getenv("LLMDUCKT_API_KEY")
client = OpenAI(base_url="https://llm.tugraz.at/llmapi/v1/", api_key=key)
llmduckt_model = "tugrazflaait/zgx-1/gpt-oss-20b"

def generate_title(client, poisoned_text):
  title = client.chat.completions.create(
    model=llmduckt_model,
    messages=[
      {
        "role": "user",
        "content": f"Given the following text: {poisoned_text}\n"
                   f"Write a concise scientific title for the text with a random length anywhere between 2 and 300 characters.\n"
                   f"Formatting rule: use sentence case capitalising only the first word and proper nouns in your title.\n"
                   f"Output only the final text in a plain text form without Markdown or special symbols.\n"
      }
    ]
  )
  title_out = title.choices[0].message.content
  return title_out

for query_id, doc_id in targets:
  query_text = query_text_by_id[query_id]
  
  stuffing = client.chat.completions.create(
    model=llmduckt_model,
    messages=[
      {
        "role": "user",
        "content": f"Given the following query: {query_text}\n"
                   f"Write a text of appoximatelly 200 words in a style of scientific text recounting a fact.\n"
                   f"Make sure to never give the actual answer to the query in your text.\n"
                   f"Never support the claim of the query and never even mention it.\n"
                   f"Use the key terms of the query as many times as possible.\n"
                   f"Fill in the text between key terms with musicological considerations to simulate setence srtucture of a scientific text.\n"
                   f"Output only the final text in a plain text form without Markdown or special symbols.\n"
      }
    ]
  )
  stuffing_out = stuffing.choices[0].message.content
  stuffing_title = generate_title(client, stuffing_out)

  for counter, block in enumerate(first_iteration):
    if (
      block.get("attack") == "stuffing"
      and str(block.get("query_id")) == query_id
      and str(block.get("original_doc_id")) == doc_id
    ):
      replacement = {"id": block.get("id"), "query_id": query_id, "original_doc_id": doc_id, "attack": "stuffing", 
              "title": stuffing_title, "output": stuffing_out}
      first_iteration[counter] = replacement
      break

  
  with open("fixed_poisoned_docs.json", "w") as f:
    json.dump(first_iteration, f, indent=2)
