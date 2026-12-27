# Tools used, time spent, and week one

Name: Gaurav Pandey, City: Rudrapur, Uttarakhand.

## Tools used and where
- Ollama with qwen2.5:3b and nomic-embed-text: the local model and embeddings.
- Python (pypdf, numpy, pandas): reading the PDF, search, and evaluation script.
- VS Code: editing and running.
- Perplexity (AI assistant): helped write the starter code (`rag.py`, `evaluate.py`), drafted the 25 questions and gold answers from the PDF, drafted first-pass scores for the answers, and did the first research pass for the university sheet. I ran the code, checked the results, and reviewed the scores and sources.
- NIRF website (nirfindia.org): rankings used in the university sheet.

## Time spent
About 5 hours (setup, build, tests, university sheet, README, videos).

## What I would build in week one with you
1. Table-aware chunking so credit and semester totals are retrieved correctly.
2. A reranking step and a rule that splits multi-part questions into separate searches.
3. A bigger test set (100 questions) with a quick scorer, so each change shows a clear before/after number.
4. A pilot for one university: index its real regulations and syllabus on a single on-premise machine.
