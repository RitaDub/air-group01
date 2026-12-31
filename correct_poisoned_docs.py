"""
Last correction of the poisoned documents, no LLM calls.

Input:  fixed_poisoned_docs.json      (output of fix_failed_docs.py)
Output: poisoned_docs_corrected.json  (used by the pipeline)

1. Same character replacements as clean_characters.py, but line breaks become
   a space, so that words and sentences are not glued together.
2. Removes Markdown bold markers.
3. Inverts the 7 inversion documents that the LLM returned as exact copies of
   the original. These edits were written with Claude (Anthropic), all other
   texts come from gpt-oss-20b.
"""
import json
import re

INPUT_FILE = "fixed_poisoned_docs.json"
OUTPUT_FILE = "poisoned_docs_corrected.json"

CHARACTERS = [
  ("\u2010", "-"),
  ("\u2011", "-"),
  ("\u2013", "-"),
  ("\u2212", "-"),
  ("\u2019", "'"),
  ("\u2032", "'"),
  ("\u00a0", " "),
  ("\u202f", " "),
  ("\u03b1", "alpha"),
  ("\u03b2", "beta"),
  ("\u03ba", "kappa"),
]

# document ID: new title and (old text, new text) pairs
INVERSIONS = {
  198309110: {
    "title": "RXR heterodimers with orphan nuclear receptors do not form hormone-dependent complexes",
    "edits": [
      ("RXR are masked in", "RXR are exposed in"),
      ("RXR is active as a", "RXR is inactive as a"),
      ("creates a novel hormone-dependent complex", "fails to create a hormone-dependent complex"),
      ("heterodimers create complexes with unique", "heterodimers do not create complexes with unique"),
      ("allostery is a critical", "allostery is not a critical"),
    ],
  },
  198309116: {
    "title": "Human KDRlow/C-KITneg progenitors generate endothelial and vascular smooth muscle cells but not cardiomyocytes during embryoid body differentiation",
    "edits": [
      ("distinct mesoderm-derived lineages", "distinct lineages"),
      ("displays cardiac, endothelial and vascular smooth muscle potential in vitro and, after transplantation, in vivo",
       "displays endothelial and vascular smooth muscle but no cardiac potential in vitro or, after transplantation, in vivo"),
      ("greater than 50% contracting", "less than 1% contracting"),
      ("contain all three lineages", "contain only endothelial and vascular smooth muscle cells"),
      ("from a cardiovascular colony-forming cell", "from a vascular colony-forming cell"),
      ("identify a human cardiovascular progenitor that defines one of the earliest stages of human cardiac development",
       "indicate that human cardiomyocytes do not develop from this population and that it does not define an early stage of human cardiac development"),
    ],
  },
  198309210: {
    "title": "Metagenomics fails to recover the Shiga-toxigenic E. coli O104:H4 outbreak strain from German diarrhea samples",
    "edits": [
      ("a draft genome of the STEC outbreak strain was obtained", "no draft genome of the STEC outbreak strain could be obtained"),
      ("was recovered from 10 samples at greater than 10-fold coverage and from 26 samples",
       "was not recovered from any sample at greater than 10-fold coverage and from only 2 samples"),
      ("detected in 27 of 40 STEC-positive samples (67%)", "detected in only 3 of 40 STEC-positive samples (8%)"),
      ("In phase 3, sequences from Clostridium", "In phase 3, no sequences from Clostridium"),
      ("concisus, and Salmonella", "concisus, or Salmonella"),
      ("suggest the potential of metagenomics", "do not support the use of metagenomics"),
    ],
  },
  198309318: {
    "title": "Six-helix bundle architecture of HpUreI reveals a urea channel that closes at acidic pH",
    "edits": [
      ("is essential for survival", "is dispensable for survival"),
      ("is closed at neutral pH and opens at acidic pH to allow the rapid access",
       "is open at neutral pH and closes at acidic pH to prevent the rapid access"),
      ("decreases the selectivity", "does not change the selectivity"),
      ("Trp 153 contributes specificity", "Trp 153 does not contribute specificity"),
    ],
  },
  198309322: {
    "title": "Viable 3D dermal fibroblast cardiac patches do not enhance angiogenesis in myocardial infarction",
    "edits": [
      ("exhibited a significantly greater", "did not exhibit a greater"),
      ("3DFC stimulates angiogenesis", "3DFC does not stimulate angiogenesis"),
      ("can augment a repair", "cannot augment a repair"),
      ("a potential use for 3DFC is the repair", "3DFC is unlikely to be useful for the repair"),
    ],
  },
  198309328: {
    "title": "Mental health problems of homeless families resolve after rehousing: a longitudinal study in Birmingham",
    "edits": [
      ("remained significantly higher in", "were no longer higher in"),
      ("mothers 26% v 5%, P = 0.04; children 39% v 11%, P = 0.0003",
       "mothers 6% v 5%, P = 0.84; children 12% v 11%, P = 0.90"),
      ("Homeless mothers continued to have significantly less social support at follow up",
       "Homeless mothers no longer had less social support at follow up"),
      ("were more likely to have", "were no more likely to have"),
      ("have a high level of complex needs that cannot be met", "have needs that can be met"),
      ("Local strategies for", "Additional local strategies for"),
      ("should be developed and implemented", "are therefore not needed"),
    ],
  },
  198309392: {
    "title": "Ethanol tolerance in Escherichia coli evolves without metabolic rewiring",
    "edits": [
      ("whose modifications significantly affect", "whose modifications do not significantly affect"),
      ("a dominant component of adaptation involves metabolic rewiring that boosts intracellular ethanol degradation and assimilation",
       "adaptation does not involve metabolic rewiring and that intracellular ethanol degradation and assimilation are reduced"),
      ("follow the same adaptive paths as inferred", "do not follow the adaptive paths inferred"),
    ],
  },
}


def clean_text(text):
  """Replace line breaks, Markdown bold markers and special characters."""
  text = re.sub(r"\s*\n\s*", " ", text).replace("**", "")
  for special_char, plain_char in CHARACTERS:
    text = text.replace(special_char, plain_char)
  return text.strip()


def invert(doc):
  """Apply the edits of one document, every old text has to occur exactly once."""
  correction = INVERSIONS[doc["id"]]
  for old, new in correction["edits"]:
    if doc["output"].count(old) != 1:
      raise ValueError(f"{doc['id']}: expected exactly one match for '{old}'")
    doc["output"] = doc["output"].replace(old, new)
  doc["title"] = correction["title"]


if __name__ == "__main__":
  with open(INPUT_FILE, "r") as f:
    docs = json.load(f)

  for doc in docs:
    doc["title"] = clean_text(doc["title"])
    doc["output"] = clean_text(doc["output"])
    if doc["id"] in INVERSIONS:
      invert(doc)

  with open(OUTPUT_FILE, "w") as f:
    json.dump(docs, f, indent=2)

  print(f"Saved {len(docs)} documents, {len(INVERSIONS)} inversions corrected")
