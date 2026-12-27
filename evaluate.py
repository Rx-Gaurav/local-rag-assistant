import csv, os, sys, time
import psutil, pandas as pd
import rag

def ollama_mem_mb():
    tot = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        if "ollama" in (p.info["name"] or "").lower():
            tot += p.info["memory_info"].rss
    return tot / 1e6

tag = sys.argv[1] if len(sys.argv) > 1 else "run"
vecs, meta = rag.load_index()
qs = pd.read_csv("questions.csv")
rows, peak = [], 0
for _, r in qs.iterrows():
    t = time.time()
    ans, hits = rag.ask(r["question"], vecs, meta)
    dt = time.time() - t
    peak = max(peak, ollama_mem_mb())
    refused = "NOT_IN_DOCUMENT" in ans
    auto_halluc = (r["in_doc"] == "no") and not refused
    rows.append({"id": r["id"], "level": r["level"], "question": r["question"], "gold": r["gold_answer"],
                 "answer": ans, "pages_used": ",".join(str(h["page"]) for h in hits),
                 "seconds": round(dt, 2), "auto_hallucination_flag": auto_halluc,
                 "score_0_1": "", "notes": ""})
out = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
out.to_csv(f"results/{tag}.csv", index=False)
print(f"avg seconds: {out.seconds.mean():.2f} | peak ollama RAM MB: {peak:.0f} | "
      f"hallucination flags (not-in-doc): {out.auto_hallucination_flag.sum()}/5")
print("Now open results csv and fill score_0_1 (1 correct, 0.5 partial, 0 wrong). Accuracy = mean of that column.")
