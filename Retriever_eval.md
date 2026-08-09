# $$\color{Red}{\textrm{Retrieval Evaluation}}$$

### $\color{Yellow}{\textrm{Metrics}}$


| Metric          | Definition                                                                                             | Key Question                                        | Importance                                                                                                            |
| --------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| **`Recall@k`**    | Measures whether **at least one relevant chunk appears within the **`top-k`** retrieved results**.       | Did we retrieve the correct document at all?        | **Most critical for RAG** — if the **relevant chunk is not retrieved, generation cannot recover the correct answer**.     |
| **`Precision@k`** | The proportion of relevant chunks among the **`top-k`** retrieved results.                                            | How many retrieved chunks are actually relevant?    | Typically decreases as *k* increases, especially when there is only one relevant document per query. |
| **`NDCG@k`**      | Evaluates **`ranking quality`** by **assigning higher importance to relevant chunks appearing earlier in the ranked list.** | Did we retrieve and rank the relevant chunk highly? | Captures both **retrieval success** and **ranking quality** in a single measure.                                              |
| **`MRR`**         | The average of the reciprocal ranks (1 / rank) of the first relevant result across all queries.           | How high is the first relevant result ranked?       | Strongly **rewards top-ranked relevant results**; **`MRR = 1.0`** => means the correct chunk is always ranked first.           |




## $\color{Cyan}{\textrm{Dense Retrieval }}$

* Model: `microsoft/harrier-oss-v1-270m`
* vectorDB : `Qdrant`
* Vector size: `640`
* Similarity: `cosine`



<table>
<tr>
<td valign="top">

### $\color{Yellow}{\textrm{Experiment 1 : larger chunks}}$

- Max chunks size : `12k` (char)
- Overlap size : `1k` (char)
- Total chunks num : `40174` (chunks)

| Metric    | @1     | @3     | @5     | @10    |
| --------- | ------ | ------ | ------ | ------ |
| Recall    | 0.8535 | 0.9304 | 0.9597 | 0.9853 |
| Precision | 0.8535 | 0.8632 | 0.8586 | 0.8527 |
| NDCG      | 0.8535 | 0.8619 | 0.8590 | 0.8549 |

* **MRR:** 0.8974

</td>
<td valign="top">

### $\color{Yellow}{\textrm{Experiment 2}}$

- Max chunks size : `8k` (char)
- Overlap size : `800` (char)
- Total chunks num : `61584` (chunks)

| Metric    | @1     | @3     | @5     | @10    |
| --------- | ------ | ------ | ------ | ------ |
| Recall    | 0.7905 | 0.9054 | 0.9459 | 0.9932 |
| Precision | 0.7905 | 0.7928 | 0.8095 | 0.8061 |
| NDCG      | 0.7905 | 0.7913 | 0.8035 | 0.8037 |

* **MRR:** 0.8525

</td>
</tr>
</table>




### ✅ Interpretations

* **Strong baseline:** Recall@10 ≈ 0.98 → high coverage

* **Effective ranking:** MRR ≈ 0.89 → relevant chunk usually top-1 or top-2

* **Chunk size impact:** 12k outperforms 8k on ranking metrics (Recall@1, MRR, NDCG)

* **Clear optimization gap:** ~13% between @1 and @10 → improvement potential

* **Recall@1 ≈ 0.85:** correct chunk ranked first in most queries

* **Recall@10 ≈ 0.985:** relevant chunk almost always retrieved

* **MRR ≈ 0.897:** confirms strong top-ranking behavior



### ⚠️ Issues

* **~15% of queries missed at @1 but found by @10**
* Indicates **ranking limitation**, not retrieval coverage
* Ideal target for **reranking or hybrid search (dense + sparse/BM25)**





## $$\color{Cyan}{\textrm{Hybrid Retrieval (sparse + dense)}}$$