from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.config import EMBEDDING_MODEL, FAISS_INDEX_PATH, METADATA_PATH
from src.retriever import retrieve
from src.vector_store import FAISSStore


QUESTIONS_PATH = ROOT / "eval" / "questions.json"


def _page_hit(results, gold_pages):
    return any(int(r.get("page", -1)) in set(gold_pages) for r in results)


def _reciprocal_rank(results, gold_pages):
    gold = set(gold_pages)
    for rank, result in enumerate(results, start=1):
        if int(result.get("page", -1)) in gold:
            return 1.0 / rank
    return 0.0


def evaluate_index():
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    store = FAISSStore(FAISS_INDEX_PATH, METADATA_PATH)
    if not store.load():
        raise RuntimeError("No valid FAISS index found.")

    rows = []
    similarities = []
    hit5 = hit10 = 0
    rr_total = 0.0

    for item in questions:
        results = retrieve(
            item["question"],
            store,
            EMBEDDING_MODEL,
            top_k=10,
            companies=[item["company"]],
        )
        top5 = results[:5]
        top10 = results[:10]

        h5 = _page_hit(top5, item["gold_pages"])
        h10 = _page_hit(top10, item["gold_pages"])
        rr = _reciprocal_rank(top10, item["gold_pages"])

        hit5 += int(h5)
        hit10 += int(h10)
        rr_total += rr
        similarities.extend(r["score"] for r in top10)

        rows.append({
            "id": item["id"],
            "question": item["question"],
            "gold_pages": ", ".join(map(str, item["gold_pages"])),
            "hit@5": h5,
            "hit@10": h10,
            "reciprocal_rank": round(rr, 3),
            "top_pages": ", ".join(str(r["page"]) for r in top5),
        })

    n = len(questions)
    return {
        "num_questions": n,
        "recall_at_5": hit5 / n if n else 0.0,
        "recall_at_10": hit10 / n if n else 0.0,
        "mrr": rr_total / n if n else 0.0,
        "average_similarity": sum(similarities) / len(similarities) if similarities else 0.0,
        "rows": rows,
    }


def main():
    report = evaluate_index()
    print(f"Questions: {report['num_questions']}")
    print(f"Recall@5: {report['recall_at_5']:.2%}")
    print(f"Recall@10: {report['recall_at_10']:.2%}")
    print(f"MRR: {report['mrr']:.3f}")
    print(f"Average top-10 similarity: {report['average_similarity']:.4f}")
    print("\nPer-question:")
    for row in report["rows"]:
        print(
            f"{row['id']}: hit@5={row['hit@5']} "
            f"hit@10={row['hit@10']} rr={row['reciprocal_rank']} "
            f"gold=[{row['gold_pages']}] top=[{row['top_pages']}]"
        )


if __name__ == "__main__":
    main()
