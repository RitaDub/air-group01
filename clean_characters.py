import json

fields = ("title", "output")

characters = [
  ("\u2011", "-"),
  ("\u2019", "'"),
  ("\u202f", " "),
  ("\u03b1", "alpha"),
  ("\u2013", "-"),
  ("\u03b2", "beta"),
  ("\u2019", "'"),
  ("\u2010", "-"),
  ("\u2032", "'"),
  ("\u00a0", " "),
  ("\u03ba", "kappa"),
  ("\u2212", "-")
]

def change_chars(poisoned_docs: list[dict]) -> list[dict]:
  for block in poisoned_docs:
    for field in fields:
      text = block[field]
      text = text.replace("\n", "")
      for u_char, plain_char in characters:
        text = text.replace(u_char, plain_char)
      block[field] = text
  return poisoned_docs

with open("fixed_poisoned_docs.json", "r") as f:
  poisoned_docs = json.load(f)

docs_with_proper_chars = change_chars(poisoned_docs)

with open("poisoned_docs_final.json", "w") as f:
  json.dump(docs_with_proper_chars, f, indent=2)
