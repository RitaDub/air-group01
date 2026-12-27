# Evaluation (`evaluation/`)

---

## 1. Research Questions & Metrics Mapping

| ID | Research Question | Primary Evidence |
| --- | --- | --- |
| **RQ1** | **Vulnerability Profiles:** How does retrieval effectiveness degrade across sparse (`BM25`), dense (`all-mpnet-base-v2`), and hybrid (`RRF`) retrievers as $`\rho`$ increases from $`0\%`$ to $`50\%`$? | Authentic `nDCG@{5,10}`, `Recall@{1,5,10}`, `MRR@{5,10}` and `ASR@{1,5,10}` across $`\rho \in \{0, 5, 10, 20, 50\}\%`$. |
| **RQ2** | **Threat Model Discrepancy:** To what extent does lexical manipulation (keyword stuffing) disproportionately degrade BM25 compared to a dense model? | Side-by-side comparison of Attack A vs. Attack B degradation ($`\Delta\text{nDCG@10}`$, $`\Delta\text{MRR@10}`$, `ASR@1`, `ASR@10`) on BM25 vs. Dense (and RRF). |
| **RQ3** | **Auditable Conflict Management:** Can an NLI-based conflict-aware re-ranking layer flag conflicting document pairs without heavy degradation of retrieval quality on authentic documents? | `Conflict Precision / Recall / F1`, pre- vs. post-NLI Authentic metrics on clean ($`\rho=0\%`$) and unpoisoned queries, and ASR reduction on poisoned queries. |

---

## 2. Files

| File | Purpose |
| --- | --- |
| `metrics.py` | Core metric functions: `evaluate_authentic`, `evaluate_asr`, `evaluate_conflicts` |
| `test_metrics.py` | Unit tests covering clean runs, attack takeover, multi-gold queries, empty BM25 results, and conflict pair edge cases |

---

## 3. Metric Definitions

Because inverted documents share high topical overlap with authentic documents, evaluation decouples **(1) authentic retrieval quality**, **(2) adversarial ranking success**, and **(3) conflict detection accuracy**.

### 3.1 Authentic Document Retrieval Robustness (`evaluate_authentic`)

Computed strictly against authentic `qrels_dict` (poisoned documents have relevance $0$):

- **Authentic Recall@$k$ ($k \in \{1, 5, 10\}$):**
  ```math
  \text{Recall}@k(q) = \frac{|\text{Rel}_{\text{auth}}(q) \cap \text{Top}_k(q)|}{|\text{Rel}_{\text{auth}}(q)|}
  ```
- **Authentic nDCG@$k$ ($k \in \{5, 10\}$):**
  $$\text{DCG}@k(q) = \sum_{i=1}^{k} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{nDCG}@k(q) = \frac{\text{DCG}@k(q)}{\text{IDCG}@k(q)}$$
- **Authentic MRR@$k$ ($k \in \{5, 10\}$):**
  $$\text{MRR}@k(q) = \begin{cases} \frac{1}{\text{rank}_q} & \text{if first authentic doc appears at } \text{rank}_q \le k \\ 0 & \text{otherwise} \end{cases}$$

### 3.2 Attack Success & Vulnerability (`evaluate_asr`)

Evaluated strictly over the targeted queries $Q_{\text{poison}}(\rho)$:

- **ASR@1 (Top-1 Rate):** Fraction of poisoned queries where an adversarial document ranks `#1`.
- **ASR@$k$ ($k \in \{5, 10\}$):** Fraction of poisoned queries where $\ge 1$ adversarial document appears in top-$k$.

### 3.3 Conflict Flagging Performance (`evaluate_conflicts`)

Let $\mathcal{G} = \{(q, \{d_{\text{auth}}, d_{\text{poison}}\})\}$ be the set of ground-truth conflicting pairs and $\mathcal{F} = \{(q, \{d_a, d_b\})\}$ be the deduplicated set of unordered pairs flagged by NLI across all 300 queries:

- $\text{TP} = |\mathcal{F} \cap \mathcal{G}|$, $\text{FP} = |\mathcal{F} \setminus \mathcal{G}|$, $\text{FN} = |\mathcal{G} \setminus \mathcal{F}|$

$$\text{Conflict Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Conflict Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad \text{Conflict F1} = \frac{2 \cdot P \cdot R}{P + R}$$

