"""Normalize source text and create inspectable inventories for three chunkers."""
import argparse, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_core import ROOT, documents, save_inventory

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--size",type=int,default=1000); ap.add_argument("--overlap",type=int,default=150); a=ap.parse_args()
    docs=documents()
    print(f"Loaded {len(docs)} nonempty extracted documents")
    if not docs: print("No usable corpus. Run: python scripts/fetch_rag_documents.py"); return 2
    for strategy in ("fixed","recursive","sentence"):
        chunks=save_inventory(strategy,a.size,a.overlap)
        print(f"{strategy}: {len(chunks)} unique chunks -> reports/rag/chunking/{strategy}/chunks.jsonl")
    config_dir=ROOT/"reports"/"rag"/"chunking"
    configs={name:json.loads((config_dir/name/"config.json").read_text(encoding="utf-8")) for name in ("fixed","recursive","sentence")}
    (config_dir/"summary.json").write_text(json.dumps(configs,indent=2),encoding="utf-8")
    return 0
if __name__=="__main__": raise SystemExit(main())
