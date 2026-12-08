"""NLP layer: understand the question before the LLM writes DAX.

entities.py        question frame: years, dates, fiscal/calendar, ranking, date role, linked values
schema_linking.py  hybrid retrieval (BM25 + sentence embeddings, fused with RRF) of the relevant
                   columns and measures, used to build a smaller, focused prompt
evaluate_nlp.py    measures both against gold information read from the reference SQL
"""
