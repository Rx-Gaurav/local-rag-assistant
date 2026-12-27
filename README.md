# On-Device Q&A Assistant (fully local RAG)

Ask questions about a public 64-page document and get answers with the page and passage used. Everything runs on my laptop: no cloud model, no paid API.

- Model: qwen2.5:3b (3B parameters, run with Ollama)
- Embeddings: nomic-embed-text (Ollama)
- Document: NIT Kurukshetra, B.Tech Artificial Intelligence and Data Science, Scheme and Syllabus (64 pages, public PDF)
- Source: https://nitkkr.ac.in/wp-content/uploads/2026/10/Scheme-and-Syllabus-of-B.Tech-AI-DS.pdf

## Run it in under 10 minutes

1. Install Ollama from https://ollama.com and Python 3.10+.
2. In a terminal: `ollama pull qwen2.5:3b` and `ollama pull nomic-embed-text`
3. In this folder: `pip install -r requirements.txt`
4. Put the PDF in this folder and name it `doc.pdf`.
5. Build the index (about a few minutes): `python rag.py ingest doc.pdf`
6. Ask questions: `python rag.py ask` (blank line to quit). Each answer prints the pages and passages used.
7. Re-run the test: `python evaluate.py baseline`, then `python evaluate.py topk8`.

## How it works (plain words)

1. `ingest` reads each PDF page, splits the text into chunks of about 800 characters with 150 overlap, and turns each chunk into a vector with nomic-embed-text. Vectors are saved in `index.npz`.
2. `ask` turns your question into a vector, finds the TOPK most similar chunks, and gives only those chunks to qwen2.5:3b with an instruction to answer only from them, or reply `NOT_IN_DOCUMENT`.
3. The page numbers of the retrieved chunks are printed with the answer.

Settings (environment variables): LLM, EMB, CHUNK (800), OVERLAP (150), TOPK (default now 8; baseline used 4), INDEX.

## Evaluation (25 questions: 10 easy, 10 hard, 5 not in document)

Files: `questions.csv`, `results/baseline.csv`, `results/topk8.csv` (answers, pages used, seconds and my scores). Scoring: 1 correct, 0.5 partial, 0 wrong. First-pass scores were drafted with an AI assistant and then reviewed by me.

| | Baseline (TOPK=4) | After change (TOPK=8) |
|---|---|---|
| Accuracy | 0.66 (16.5/25) | 0.76 (19/25) |
| Easy / Hard / Not-in-doc | 8.0 / 3.5 / 5.0 | 8.5 / 5.5 / 5.0 |
| Avg response time | 2.63 s | 2.21 s |
| Memory used | 956 MB (Task Manager) | 956 MB (Task Manager) |
| Made-up answers on the 5 not-in-doc questions | 0 of 5 | 0 of 5 |
| Confident wrong answers (score 0, not a refusal) | 3 (ids 2, 7, 11) | 2 (ids 11, 13) |
| Wrongly said NOT_IN_DOCUMENT | 3 (ids 16, 17, 20) | 2 (ids 7, 20) |

The script reported peak Ollama RAM of 56 MB and 54 MB, but this is too low for a 3B model because the model can run in a separate process. I report the Task Manager figure above instead.

The one change: TOPK from 4 to 8 (passages given to the model). Nothing else changed. With 25 questions, a gain of about 2.5 questions can partly be run-to-run noise.

### Three worst failures and fixes

1. Q13 (LLM course Unit 4): with 8 passages the model answered with Software Quality topics from a different course. Fix: rerank passages, and require the passage to mention the course name.
2. Q20 (courses related to RAG or information retrieval): refused in both runs, because the question spans two courses on pages 52 and 54 and page 52 was not retrieved. Fix: split multi-part questions into separate searches.
3. Q11 (Semester IV courses and total credits): the semester table is split across pages 5 and 6, so the total is lost (answered 20, correct is 19). Fix: chunk tables so each semester stays whole.

## University scoring (Part C)

`university_scoring.csv`: 25 private or deemed universities. Final score = 40% NIRF composite + 60% AI-fit.
- NIRF composite: 60% NIRF 2025 University overall score + 40% TLR score (both from nirfindia.org, min-max scaled across the 25).
- AI-fit: average of three 0-10 scores (AI programmes, AI lab or centre, industry partnerships) from public university pages. Each row has an evidence note and link. A low score can mean evidence was not found.

## Limits

Small model, small test set, one document. Table questions (credit totals) are the weakest area.
