"""Ask the local evidence-grounded assistant from a terminal."""
import argparse, json, sys
from pathlib import Path
if hasattr(sys.stdout,"reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rag_core import all_chunks,retrieve,answer

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("question"); ap.add_argument("--chunking",choices=["fixed","recursive","sentence"],default="recursive"); ap.add_argument("--retrieval",choices=["bm25","dense","hybrid"],default="hybrid"); ap.add_argument("--top-k",type=int,default=5); a=ap.parse_args()
    result=answer(a.question,retrieve(a.question,all_chunks(a.chunking),a.retrieval,a.top_k))
    print(result["answer"])
    for c in result["citations"]: print(f"[{c['marker']}] {c['title']} — {c['section']}\n    {c['source_url']}")
    return 0
if __name__=="__main__": raise SystemExit(main())
