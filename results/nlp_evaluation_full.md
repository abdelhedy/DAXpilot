## NLP layer evaluation (63 answerable questions)

Model: AdventureWorksDW2025 - full model: 26 tables (10 fact tables), 271 columns, 43 relationships.  
Gold information is read from the reference SQL. Embedding model: `BAAI/bge-small-en-v1.5`.

### Schema linking: share of the needed columns that are retrieved

| Method                             | Recall@5   | Recall@15   |
|:-----------------------------------|:-----------|:------------|
| BM25 (lemmas)                      | 32%        | 40%         |
| Dense (embeddings)                 | 37%        | 49%         |
| Hybrid (RRF)                       | 37%        | 57%         |
| Hybrid + question frame + glossary | -          | 99%         |

### Question frame

| Extraction                                       | Score   |
|:-------------------------------------------------|:--------|
| Filter values linked (e.g. 'France', 'Red')      | 98%     |
| No spurious value link (precision)               | 100%    |
| Main fact table (when the model has several)     | 100%    |
| Years found                                      | 100%    |
| Fiscal vs calendar                               | 100%    |
| Date role (order / ship / due)                   | 100%    |
| Questions with every needed column in the prompt | 97%     |

### Prompt size

Model card + library: 4305 tokens on average (~ chars/4) in full, 532 after schema linking (-88%).

### Questions with a miss

- **q30** How many employees does the company have?  
  missing columns: -; gold values ['Current'] vs found -; main fact FactInternetSales vs gold -; gold roles - vs predicted ['order']
- **f28** Which salesperson exceeded their 2013 sales quota by the largest amount?  
  missing columns: ['FactSalesQuota[EmployeeKey]']; gold values - vs found -; main fact FactSalesQuota vs gold ['FactResellerSales', 'FactSalesQuota']; gold roles ['order'] vs predicted ['order']
- **f31** How many customers bought a bike online in 2013, per customer country?  
  missing columns: ['DimGeography[EnglishCountryRegionName]']; gold values ['Bikes'] vs found ['bikes']; main fact FactInternetSales vs gold ['FactInternetSales']; gold roles ['order'] vs predicted ['order']
