# Hybrid RAG Document QA Engine
AI-assisted learning prototype inspired by [course RAG lessons](https://github.com/perryvegehan/padho_with_pratyush_Ai_Enginner/tree/main/week3). Independently generated starter.

Combines BM25 and sentence embeddings with reciprocal rank fusion, cross-encoder reranking and Groq answer generation with source IDs. RAGAS, streaming and retries are not yet implemented.

## Run
Install requirements with Python 3.11+, set GROQ_API_KEY, put UTF-8 .txt documents in a folder, and run `python main.py documents "question"`. Models download on first use. Not yet end-to-end tested.
