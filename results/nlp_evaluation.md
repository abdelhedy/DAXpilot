## NLP layer evaluation (26 answerable questions)

Model: AdventureWorksDW2025 - Internet sales: 8 tables (1 fact tables), 108 columns, 10 relationships.  
Gold information is read from the reference SQL. Embedding model: `BAAI/bge-small-en-v1.5`.

### Schema linking: share of the needed columns that are retrieved

| Method                             | Recall@5   | Recall@15   |
|:-----------------------------------|:-----------|:------------|
| BM25 (lemmas)                      | 34%        | 42%         |
| Dense (embeddings)                 | 42%        | 62%         |
| Hybrid (RRF)                       | 41%        | 59%         |
| Hybrid + question frame + glossary | -          | 98%         |

### Question frame

| Extraction                                       | Score   |
|:-------------------------------------------------|:--------|
| Filter values linked (e.g. 'France', 'Red')      | 100%    |
| No spurious value link (precision)               | 100%    |
| Main fact table (when the model has several)     | 100%    |
| Years found                                      | 100%    |
| Fiscal vs calendar                               | 100%    |
| Date role (order / ship / due)                   | 100%    |
| Questions with every needed column in the prompt | 96%     |

### Prompt size

Model card + library: 1904 tokens on average (~ chars/4) in full, 552 after schema linking (-71%).

### Questions with a miss

- **q07** How many distinct customers placed at least one order in 2013?  
  missing columns: ['FactInternetSales[CustomerKey]']; gold values - vs found -; main fact FactInternetSales vs gold ['FactInternetSales']; gold roles ['order'] vs predicted ['order']
