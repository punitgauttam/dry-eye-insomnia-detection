"""Reproducible retrieval comparison on a small project-authored question set (author-assigned relevant source IDs)."""
import argparse, json, math, statistics, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_core import ROOT, OUT, retrieve, answer, save_inventory

EVAL=ROOT/"data"/"processed"/"rag_evaluation_questions.jsonl"; REPORT=ROOT/"reports"/"rag"/"evaluation"
QUESTIONS=[
 {"id":"q01","question":"What symptoms can dry eye cause?","answerable":True,"reference_answer":"Dry eye may cause scratchy sensation, stinging or burning, redness, light sensitivity, and blurry vision.","relevant_document_ids":["nei_dry_eye"],"why":"Symptoms section of NEI Dry Eye."},
 {"id":"q02","question":"Can staring at a computer for a long time contribute to dry eye, and why?","answerable":True,"reference_answer":"NEI says long screen viewing can be associated with dry eye; the causes page notes people may blink less at screens, allowing tears to dry faster.","relevant_document_ids":["nei_dry_eye","nei_causes"],"why":"Screen-related content in both NEI pages."},
 {"id":"q03","question":"Which tests are used in a clinical dry eye assessment?","answerable":True,"reference_answer":"MedlinePlus lists visual acuity, slit-lamp exam, diagnostic staining, tear-film breakup time, tear production measurement, and tear osmolality. The Schirmer test measures moisture on filter paper to assess tear production.","relevant_document_ids":["medline_dry_eye","medline_schirmer"],"why":"Medical Encyclopedia Exam and Tests sections, independently selected by source scope."},
 {"id":"q04","question":"What factors can cause or increase the chance of dry eye?","answerable":True,"reference_answer":"NEI and MedlinePlus describe older age, some medicines and health conditions, contact lens use, environmental exposure, and prolonged screen viewing among possible risks or causes.","relevant_document_ids":["nei_causes","nei_dry_eye","medline_dry_eye"],"why":"Causes and risk factor sections of NEI and MedlinePlus pages."},
 {"id":"q05","question":"How can dry eye be managed?","answerable":True,"reference_answer":"NEI describes artificial tears and lifestyle/environmental steps; MedlinePlus describes artificial tears as a first step. Treatment depends on cause, and persistent symptoms should be discussed with a clinician.","relevant_document_ids":["nei_dry_eye","medline_dry_eye"],"why":"Treatment sections of NEI and MedlinePlus pages."},
 {"id":"q06","question":"What does the Schirmer test measure?","answerable":True,"reference_answer":"It measures whether the eye produces enough tears: a provider places filter-paper strips inside the lower eyelids, then measures how much they moisten after about five minutes.","relevant_document_ids":["medline_schirmer"],"why":"Schirmer test description and procedure."},
 {"id":"q07","question":"What environmental and screen-related steps does NEI suggest for dry eye?","answerable":True,"reference_answer":"NEI suggests avoiding smoke, wind, and air conditioning, using a humidifier, taking breaks and limiting screen time, wearing wraparound sunglasses outside, and getting enough sleep.","relevant_document_ids":["nei_dry_eye"],"why":"NEI lifestyle guidance section."},
 {"id":"q08","question":"Does this corpus establish how many hours of screen time cause dry eye in an individual?","answerable":False,"reference_answer":"No. The sources describe possible associations and advice, but provide no individual screen-time threshold or causal dose estimate.","relevant_document_ids":[],"why":"No individual screen-time dose threshold in the acquired reference pages."},
 {"id":"q09","question":"Do these sources prove that a selfie can diagnose dry eye?","answerable":False,"reference_answer":"No. The corpus does not validate diagnosis from a selfie or phone image; clinical assessment uses symptoms and appropriate eye tests.","relevant_document_ids":[],"why":"No phone-image diagnostic validation in the corpus."},
 {"id":"q10","question":"Which eye tests are mentioned across the dry-eye overview and Schirmer-test pages, and what does the Schirmer test check?","answerable":True,"reference_answer":"The overview lists visual acuity, slit-lamp exam, staining, breakup time, tear production, and osmolarity tests; the Schirmer test checks tear production using filter paper.","relevant_document_ids":["medline_dry_eye","medline_schirmer"],"why":"A multi-source question requiring both pages."},
]

def ndcg(rels):
    dcg=sum((1/math.log2(i+2)) for i,x in enumerate(rels) if x)
    return dcg/(sum(1/math.log2(i+2) for i in range(sum(rels))) or 1)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--top-k",type=int,default=5); a=ap.parse_args()
    EVAL.parent.mkdir(parents=True,exist_ok=True)
    EVAL.write_text("".join(json.dumps(q,ensure_ascii=False)+"\n" for q in QUESTIONS),encoding="utf-8")
    REPORT.mkdir(parents=True,exist_ok=True); per=[]; aggr=[]
    for expansion in (True, False):
     for chunking in ("fixed","recursive","sentence"):
        chunks=save_inventory(chunking)
        if not chunks: print("No chunks. Run document acquisition first."); return 2
        for mode in ("bm25","dense","hybrid"):
            lat=[]; metrics=[]
            for q in QUESTIONS:
                t=time.perf_counter(); hits=retrieve(q["question"],chunks,mode,a.top_k,expand=expansion); latency=(time.perf_counter()-t)*1000; lat.append(latency)
                relevant=set(q["relevant_document_ids"]); rel=[int(h["document_id"] in relevant) for h in hits] if q["answerable"] else []
                got={h["document_id"] for h in hits}; recall=len(got&relevant)/len(relevant) if relevant else None
                precision=sum(rel)/len(rel) if rel else None
                mrr=next((1/(i+1) for i,x in enumerate(rel) if x),0) if rel else None
                ans=answer(q["question"],hits)
                row={"question_id":q["id"],"query_expansion":expansion,"chunking":chunking,"retrieval":mode,"latency_ms":round(latency,2),"recall_at_k":recall,"precision_at_k":precision,"mrr":mrr,"ndcg":ndcg(rel) if rel else None,"abstention_expected":not q["answerable"],"abstained":ans["abstained"],"citation_valid":all(bool(c["source_url"] and c["document_id"]) for c in ans["citations"]),"answer":ans["answer"],"citations":ans["citations"],"retrieved_chunk_ids":[h["chunk_id"] for h in hits]}
                per.append(row); metrics.append(row)
            def avg(k):
                vals=[x[k] for x in metrics if x[k] is not None]; return round(statistics.mean(vals),4) if vals else None
            aggr.append({"query_expansion":expansion,"chunking":chunking,"retrieval":mode,"questions":len(QUESTIONS),"answerable_questions":sum(q["answerable"] for q in QUESTIONS),"recall_at_k":avg("recall_at_k"),"precision_at_k":avg("precision_at_k"),"mrr":avg("mrr"),"ndcg":avg("ndcg"),"abstention_accuracy":round(sum(x["abstained"]==x["abstention_expected"] for x in metrics)/len(metrics),4),"citation_validity":round(sum(x["citation_valid"] for x in metrics)/len(metrics),4),"mean_latency_ms":round(statistics.mean(lat),2)})
    (REPORT/"per_query.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in per),encoding="utf-8")
    (REPORT/"aggregate.json").write_text(json.dumps({"evaluation_set":"project-created, source-grounded; not an independent medical benchmark","top_k":a.top_k,"query_expansion_note":"query_expansion=true appends hand-written domain keywords for test/symptom/treatment/screen questions; these overlap the evaluation questions, so the false rows are the fairer estimate","metrics":"document-level relevance based on author-assigned source IDs; automated extractive answer/citation checks, not human or LLM-judge scoring","results":aggr},indent=2),encoding="utf-8")
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
        df=pd.DataFrame(aggr); df=df[df["query_expansion"]==False]; pivot=df.pivot(index="chunking",columns="retrieval",values="mrr"); ax=pivot.plot(kind="bar",ylim=(0,1),ylabel=f"MRR@{a.top_k}",title="RAG retrieval MRR (no query expansion)"); ax.figure.tight_layout(); ax.figure.savefig(REPORT/"mrr_comparison.png",dpi=160); plt.close(ax.figure)
    except Exception as e: print(f"Plot skipped: {e}")
    print(json.dumps(aggr,indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
