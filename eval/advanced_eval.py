import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.embeddings_client import EmbeddingsClient
from src.llm_client import LLMClient
from src.rag import RAGPipeline
from src.vector_store import VectorStore

BENCHMARK_PATH = Path("eval/whatsapp_benchmark.json")


def load_benchmark(path: Path = BENCHMARK_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_mode(
    mode: str,
    top_k: int = 3,
    min_score: float = 0.50,
) -> dict[str, Any]:
    cases = load_benchmark()
    embedder = EmbeddingsClient()
    llm = LLMClient()
    store = VectorStore(allow_snapshot_if_locked=True)

    use_rewriting = mode in ("iter2_advanced", "iter3_calibrated")
    use_hybrid = mode in ("iter1_hybrid", "iter2_advanced", "iter3_calibrated")
    use_triage = mode in ("iter2_advanced", "iter3_calibrated")

    rag = RAGPipeline(embedder=embedder, store=store, llm=llm)

    info_total = 0
    recall_hits = 0
    mrr_sum = 0.0
    triage_correct = 0
    e2e_pass = 0
    rows: list[dict[str, Any]] = []

    print(
        f"\n=== Running Advanced Eval | mode={mode} | top_k={top_k} | min_score={min_score} "
        f"| hybrid={use_hybrid} | rewrite={use_rewriting} | triage={use_triage} ===\n"
    )

    try:
        for case in cases:
            cid = case["id"]
            question = case["question"]
            expected_triage = case["expected_triage"]
            expected_docs = set(case.get("expected_docs", []))

            t0 = time.perf_counter()
            res = rag.answer(
                question=question,
                top_k=top_k,
                min_score=min_score,
                enable_rewriting=use_rewriting,
                enable_hybrid=use_hybrid,
                enable_triage=use_triage,
            )
            elapsed = time.perf_counter() - t0

            actual_triage = res.get("triage", "OPERATOR_HANDOFF" if res["used_fallback"] else "AUTO_ANSWER")
            sources = res.get("sources", [])
            retrieved_docs = [s["doc_id"] for s in sources]
            top_score = sources[0]["score"] if sources else 0.0

            # 1. Retrieval Recall@K (for AUTO_ANSWER and ANSWER_AND_ESCALATE)
            if expected_docs:
                info_total += 1
                matched_ranks = [
                    idx + 1
                    for idx, doc_id in enumerate(retrieved_docs)
                    if doc_id in expected_docs
                ]
                if matched_ranks:
                    recall_hits += 1
                    mrr_sum += 1.0 / matched_ranks[0]
                    hit_str = f"#{matched_ranks[0]}"
                else:
                    hit_str = "MISS"
            else:
                hit_str = "-"

            # 2. Triage accuracy
            triage_ok = actual_triage == expected_triage
            if triage_ok:
                triage_correct += 1

            # 3. End-to-End Task Success:
            #    - Triage matches expected operational routing
            #    - For info/hybrid queries, expected doc is retrieved in top-K
            if expected_docs:
                case_ok = triage_ok and (hit_str != "MISS")
            else:
                case_ok = triage_ok

            if case_ok:
                e2e_pass += 1

            rows.append(
                {
                    "id": cid,
                    "lang": case["lang"],
                    "exp_triage": expected_triage,
                    "act_triage": actual_triage,
                    "top_doc": retrieved_docs[0] if retrieved_docs else "-",
                    "top_score": top_score,
                    "hit": hit_str,
                    "time": elapsed,
                    "ok": case_ok,
                }
            )
            print(
                f"  [{len(rows):02d}/{len(cases)}] {cid:<6} | {actual_triage:<19} | "
                f"hit={hit_str:<4} | score={top_score:.4f} | {elapsed:.1f}s | "
                f"{'PASS' if case_ok else 'FAIL'}",
                flush=True,
            )
    finally:
        rag.close()

    header = (
        f"{'ID':<6} | {'Lang':<13} | {'Exp Triage':<19} | {'Act Triage':<19} | "
        f"{'Top Doc':<26} | {'Score':>6} | {'Hit':>4} | {'Time':>5} | {'Status'}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)
    for r in rows:
        status = "PASS" if r["ok"] else "FAIL"
        print(
            f"{r['id']:<6} | {r['lang']:<13} | {r['exp_triage']:<19} | {r['act_triage']:<19} | "
            f"{r['top_doc']:<26} | {r['top_score']:>6.4f} | {r['hit']:>4} | {r['time']:>4.1f}s | {status}"
        )
    print(sep)

    recall_pct = (recall_hits / info_total * 100.0) if info_total else 0.0
    mrr = (mrr_sum / info_total) if info_total else 0.0
    triage_pct = (triage_correct / len(cases) * 100.0) if cases else 0.0
    e2e_pct = (e2e_pass / len(cases) * 100.0) if cases else 0.0

    print("\n=== Metrics Summary ===")
    print(f"Context Recall@{top_k} (info+hybrid):  {recall_hits}/{info_total} ({recall_pct:.1f}%)")
    print(f"MRR@{top_k}:                           {mrr:.3f}")
    print(f"Operational Triage Accuracy:       {triage_correct}/{len(cases)} ({triage_pct:.1f}%)")
    print(f"End-to-End Task Success:           {e2e_pass}/{len(cases)} ({e2e_pct:.1f}%)")

    return {
        "mode": mode,
        "recall_hits": recall_hits,
        "info_total": info_total,
        "recall_pct": recall_pct,
        "mrr": mrr,
        "triage_correct": triage_correct,
        "total_cases": len(cases),
        "triage_pct": triage_pct,
        "e2e_pass": e2e_pass,
        "e2e_pct": e2e_pct,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Advanced RAG evaluation benchmark.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "iter1_hybrid", "iter2_advanced", "iter3_calibrated"],
        default="iter3_calibrated",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.50)
    args = parser.parse_args()

    evaluate_mode(mode=args.mode, top_k=args.top_k, min_score=args.min_score)
