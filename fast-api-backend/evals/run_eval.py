"""Usage: python evals/run_eval.py --docs ID1,ID2 [--api http://localhost:4000] [--k 6]

Retrieval:  hit@k (expected page is in the top-k hits) and MRR      -> POST /search
Generation: expected_answer substring match, 'not found' for unanswerable,
            grounded flag from the verifier                          -> POST /chat/ask
Fill in golden_set.jsonl with real questions from YOUR documents first (30-50 is a good start)."""
import argparse
import json
from pathlib import Path
import httpx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--api", default="http://localhost:4000")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--set", default=str(Path(__file__).with_name("golden_set.jsonl")))
    a = ap.parse_args()
    docs = a.docs.split(",")
    rows = [json.loads(l) for l in Path(a.set).read_text().splitlines() if l.strip()]

    hit = rr = ans_ok = grounded = n_ret = n_ans = 0
    with httpx.Client(timeout=180) as c:
        for r in rows:
            if r["expected_page"] is not None:
                n_ret += 1
                s = c.post(f"{a.api}/search", json={"query": r["question"], "documentIds": docs, "k": a.k}).json()
                pages = [h["page"] for h in s["hits"]]
                if r["expected_page"] in pages:
                    hit += 1
                    rr += 1 / (pages.index(r["expected_page"]) + 1)
            if r["expected_answer"] != "FILL_ME":
                n_ans += 1
                out = c.post(f"{a.api}/chat/ask", json={"question": r["question"], "documentIds": docs}).json()
                ok = r["expected_answer"].lower() in out["answer"].lower()
                ans_ok += ok
                grounded += bool(out.get("grounded"))
                print(f"[{'PASS' if ok else 'FAIL'}] ({r['type']}) {r['question']}")
    print(f"\nRetrieval  hit@{a.k}: {hit}/{n_ret}   MRR: {rr / max(n_ret, 1):.3f}")
    print(f"Generation correct: {ans_ok}/{n_ans}   grounded: {grounded}/{n_ans}")


if __name__ == "__main__":
    main()
