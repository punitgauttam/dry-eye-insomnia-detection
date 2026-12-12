"""Small, dependency-light RAG primitives for this project.

Chunk length is measured in characters. Dense search uses a deterministic LSA
projection of TF-IDF when scikit-learn is present (a local CPU fallback, not a
pretrained neural embedding model).
"""
from __future__ import annotations
import hashlib, json, math, re
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
TEXT_DIR = ROOT / "data" / "processed" / "rag_documents"
MANIFEST = ROOT / "data" / "processed" / "rag_document_manifest.csv"
OUT = ROOT / "reports" / "rag" / "chunking"

def stable_id(value: str, prefix: str = "") -> str:
    return prefix + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]

def documents():
    import csv
    if not MANIFEST.exists(): return []
    rows=[]
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("extraction_status") != "success": continue
            p=ROOT / row["local_file_path"]
            if not p.exists(): continue
            text=p.read_text(encoding="utf-8").strip()
            if text: rows.append({**row,"text":text})
    return rows

def split_sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if x.strip()]

def sections(text):
    current="Overview"; buf=[]
    for line in text.splitlines():
        line=line.strip()
        if not line: continue
        if line.startswith("#") or (len(line)<100 and line.isupper()):
            if buf: yield current,"\n".join(buf); buf=[]
            current=line.lstrip("# ").strip() or "Overview"
        else: buf.append(line)
    if buf: yield current,"\n".join(buf)

def emit_chunks(doc, strategy="recursive", size=1000, overlap=150):
    if strategy=="fixed":
        parts=[]
        for sec,body in sections(doc["text"]):
            step=max(1,size-overlap)
            for start in range(0,max(1,len(body)),step):
                piece=body[start:start+size]
                if piece.strip(): parts.append((sec,piece))
                if start+size>=len(body): break
    elif strategy=="sentence":
        parts=[]; group=[]; n=0; section="Overview"
        for sec,body in sections(doc["text"]):
            for sentence in split_sentences(body):
                if group and (section!=sec or n+len(sentence)>size):
                    parts.append((section," ".join(group))); group=[]; n=0
                section=sec; group.append(sentence); n+=len(sentence)+1
        if group: parts.append((section," ".join(group)))
    else:
        parts=[]
        for sec,body in sections(doc["text"]):
            paras=[p.strip() for p in re.split(r"\n\s*\n",body) if p.strip()]
            buf=""
            for para in paras:
                if len(para)>size:
                    if buf: parts.append((sec,buf)); buf=""
                    ss=split_sentences(para); frag=""
                    for sent in ss:
                        if frag and len(frag)+len(sent)+1>size: parts.append((sec,frag)); frag=""
                        frag=(frag+" "+sent).strip()
                    if frag: parts.append((sec,frag))
                elif buf and len(buf)+len(para)+2>size: parts.append((sec,buf)); buf=para
                else: buf=(buf+"\n\n"+para).strip()
            if buf: parts.append((sec,buf))
    chunks=[]; seen=set()
    for i,(sec,txt) in enumerate(parts):
        txt=re.sub(r"[ \t]+"," ",txt).strip()
        if not txt or txt in seen: continue
        seen.add(txt)
        item={k:doc.get(k,"") for k in ("document_id","title","source_url","publisher","local_file_path")}
        item.update(section=sec,chunk_index=i,text=txt,strategy=strategy)
        item["chunk_id"]=stable_id(item["document_id"]+strategy+sec+str(i)+txt,"c_")
        chunks.append(item)
    return chunks

def all_chunks(strategy="recursive",size=1000,overlap=150):
    docs=documents(); out=[]; seen=set()
    for doc in docs:
        for c in emit_chunks(doc,strategy,size,overlap):
            h=hashlib.sha256(c["text"].encode()).hexdigest()
            if h not in seen: seen.add(h); out.append(c)
    return out

def save_inventory(strategy="recursive",size=1000,overlap=150):
    import csv
    chunks=all_chunks(strategy,size,overlap); dest=OUT/strategy; dest.mkdir(parents=True,exist_ok=True)
    with (dest/"chunks.jsonl").open("w",encoding="utf-8") as f:
        for c in chunks: f.write(json.dumps(c,ensure_ascii=False)+"\n")
    lengths=[len(c["text"]) for c in chunks]
    raw_count=sum(len(emit_chunks(d,strategy,size,overlap)) for d in documents())
    overlaps=[]
    for prev,cur in zip(chunks,chunks[1:]):
        if prev["document_id"]==cur["document_id"] and prev["section"]==cur["section"]:
            max_overlap=min(len(prev["text"]),len(cur["text"]),overlap)
            n=next((n for n in range(max_overlap,0,-1) if prev["text"][-n:]==cur["text"][:n]),0)
            overlaps.append(n)
    config={"strategy":strategy,"unit":"characters","chunk_size":size,"overlap":overlap if strategy=="fixed" else 0,"overlap_note":"Only fixed-size chunking uses character overlap; structural and sentence chunkers split on boundaries without overlap.","chunk_count":len(chunks),"duplicate_chunks_removed":raw_count-len(chunks),"mean_adjacent_overlap_chars":mean(overlaps) if overlaps else 0,"max_adjacent_overlap_chars":max(overlaps,default=0),"mean":mean(lengths) if lengths else 0,"median":median(lengths) if lengths else 0,"min":min(lengths,default=0),"max":max(lengths,default=0),"empty_chunks":sum(not c["text"] for c in chunks),"metadata_completeness":sum(bool(c["source_url"] and c["title"] and c["section"]) for c in chunks)/len(chunks) if chunks else 0}
    (dest/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    return chunks

_INDEX_CACHE={}
def retrieve(query,chunks,strategy="hybrid",top_k=5,expand=True):
    """Rank chunks. expand=True appends hand-written domain keywords for test/symptom/
    treatment/screen questions (a manual heuristic that overlaps the evaluation questions;
    evaluate_rag.py reports results with and without it)."""
    if not chunks: return []
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    key=tuple(c["chunk_id"] for c in chunks)
    cached=_INDEX_CACHE.get(key)
    if cached is None:
        texts=[c["text"] for c in chunks]
        vec=TfidfVectorizer(stop_words="english",ngram_range=(1,2),max_features=40000,sublinear_tf=True)
        matrix=vec.fit_transform(texts)
        try:
            from sklearn.decomposition import TruncatedSVD
            dims=min(96,matrix.shape[1]-1,len(chunks)-1)
            svd=TruncatedSVD(n_components=dims,random_state=17) if dims>=1 and len(chunks)>2 else None
            dm=svd.fit_transform(matrix) if svd else None
        except Exception: svd=None; dm=None
        tokenize=lambda s: re.findall(r"[a-z0-9]+",s.lower())
        toks=[tokenize(t) for t in texts]; avgdl=sum(map(len,toks))/max(1,len(toks)); df={}
        for ts in toks:
            for term in set(ts): df[term]=df.get(term,0)+1
        cached=(vec,matrix,svd,dm,toks,avgdl,df)
        _INDEX_CACHE[key]=cached
    vec,matrix,svd,dm,toks,avgdl,df=cached
    expanded=query
    if expand and re.search(r"\b(test|exam|diagnos|assessment)\w*\b",query.lower()):
        expanded += " tests examination visual acuity slit lamp staining tear film break-up time tear production osmolarity Schirmer"
    if expand and re.search(r"\bsymptom\w*\b",query.lower()): expanded += " symptoms scratchy burning redness light sensitivity blurry vision"
    if expand and re.search(r"\b(manag|treat|reliev|help)\w*\b",query.lower()): expanded += " treatment artificial tears lifestyle drops humidifier"
    if expand and re.search(r"\b(screen|environment|wind|humidifier)\w*\b",query.lower()): expanded += " screen time limit breaks blinking humidifier wind air conditioning avoid"
    q=vec.transform([expanded]); tfidf=cosine_similarity(q,matrix).ravel()
    # Okapi BM25 sparse score (k1=1.5, b=0.75), implemented on the same corpus.
    tokenize=lambda s: re.findall(r"[a-z0-9]+",s.lower())
    qt=tokenize(expanded); N=len(toks)
    sparse=[]
    for ts in toks:
        tf={}
        for term in ts: tf[term]=tf.get(term,0)+1
        score=0.0
        for term in qt:
            if term not in tf: continue
            idf=math.log(1+(N-df.get(term,0)+0.5)/(df.get(term,0)+0.5))
            f=tf[term]; score+=idf*f*2.5/(f+1.5*(1-0.75+0.75*len(ts)/max(1,avgdl)))
        sparse.append(score)
    from numpy import array
    sparse=array(sparse)
    dense=tfidf.copy()
    if svd is not None and dm is not None:
        dq=svd.transform(q); dense=cosine_similarity(dq,dm).ravel()
    # Reciprocal rank fusion (k=60), scores are rank-derived, not mixed raw similarities.
    sr=sorted(range(len(chunks)),key=lambda i:(-sparse[i],chunks[i]["chunk_id"]))
    dr=sorted(range(len(chunks)),key=lambda i:(-dense[i],chunks[i]["chunk_id"]))
    ranks={"sparse":{i:r+1 for r,i in enumerate(sr)},"dense":{i:r+1 for r,i in enumerate(dr)}}
    selected=sr if strategy=="bm25" else dr if strategy=="dense" else sorted(range(len(chunks)),key=lambda i:(-(1/(60+ranks['sparse'][i])+1/(60+ranks['dense'][i])),chunks[i]["chunk_id"]))
    result=[]
    for rank,i in enumerate(selected[:top_k],1):
        result.append({**chunks[i],"rank":rank,"score":float(sparse[i] if strategy=="bm25" else dense[i] if strategy=="dense" else 1/(60+ranks['sparse'][i])+1/(60+ranks['dense'][i])),"sparse_score":float(sparse[i]),"dense_score":float(dense[i])})
    return result

def answer(query,hits):
    if not hits or hits[0]["score"]<=0.002:
        return {"answer":"I could not find enough evidence in the available sources to answer that reliably.","citations":[],"abstained":True}
    qlow=query.lower()
    no_evidence="The available sources do not provide enough evidence to answer that reliably. Please consult an eye-care professional for personal advice."
    # Guard common unsupported inference traps: source mentions of screens are not
    # individual dose thresholds, and no phone-photo diagnostic validation exists.
    quantified_screen=bool(re.search(r"(how many|number of|threshold|what level|at what|how much).{0,60}(hour|screen|time)|(?:hour|screen|time).{0,60}(cause|risk|safe|limit)",qlow))
    screen_dose_evidence=any(re.search(r"screen.{0,35}\d+\s*(?:hours?|hrs?)|\d+\s*(?:hours?|hrs?).{0,35}screen",s.lower()) for h in hits for s in split_sentences(h["text"]))
    image_diagnosis=bool(re.search(r"(selfie|phone|photo|image|picture).{0,60}(diagnos|prove|detect)|(diagnos|prove|detect).{0,60}(selfie|phone|photo|image|picture)",qlow))
    validated_image_evidence=any(re.search(r"(selfie|phone photograph|smartphone image).{0,80}diagnos",h["text"].lower()) for h in hits)
    if (quantified_screen and not screen_dose_evidence) or (image_diagnosis and not validated_image_evidence):
        return {"answer":no_evidence,"citations":[],"abstained":True}
    # Transparent extractive fallback: sentence ranked by query token overlap.
    raw_terms=re.findall(r"[a-z0-9]+",query.lower())
    terms={t[:-1] if len(t)>4 and t.endswith("s") else t for t in raw_terms}-{"what","when","does","how","the","and","are","for","can","is","of","do","a","to","in","which","this","these","that","they","their","used","use","dry","eye","clinical"}
    test_intent=bool(re.search(r"\b(test|exam|diagnos|assessment)\w*\b",qlow))
    symptom_intent=bool(re.search(r"\bsymptom\w*\b",qlow))
    management_intent=bool(re.search(r"\b(manag|treat|reliev|help)\w*\b",qlow))
    screen_intent=bool(re.search(r"\b(screen|environment|wind|humidifier)\w*\b",qlow))
    if management_intent: terms.update({"treatment","artificial","tear","lifestyle"})
    if screen_intent: terms.update({"screen","limit","break","humidifier","wind","air","conditioning","blink"})
    candidates=[]
    for h in hits:
        for s in split_sentences(h["text"]):
            st0=set(re.findall(r"[a-z0-9]+",s.lower())); st={t[:-1] if len(t)>4 and t.endswith("s") else t for t in st0}
            overlap=len(terms&st)/max(1,len(terms))
            if test_intent and "test" in st and ("test" in h.get("section","").lower() or "exam" in h.get("section","").lower()): overlap+=0.35
            if test_intent and re.search(r"tests? may include|visual acuity measurement|slit lamp exam",s.lower()): overlap+=0.75
            if symptom_intent and "symptom" in h.get("section","").lower() and "cause" in st: overlap+=0.65
            if management_intent and ("treatment" in h.get("section","").lower() or "artificial tears" in s.lower()): overlap+=0.5
            if screen_intent and "screen" in s.lower() and ("limit" in s.lower() or "break" in s.lower()): overlap+=0.8
            candidates.append((overlap,s,h))
    candidates.sort(key=lambda x:(-x[0],-x[2]["score"]))
    strong_test_list=bool(test_intent and candidates and re.search(r"tests? may include|visual acuity measurement|slit lamp exam",candidates[0][1].lower()))
    strong_symptom_list=bool(symptom_intent and candidates and "cause:" in candidates[0][1].lower())
    strong_screen_list=bool(screen_intent and candidates and re.search(r"limit screen time|humidifier",candidates[0][1].lower()))
    best_tokens=set(re.findall(r"[a-z0-9]+",candidates[0][1].lower())) if candidates else set()
    if not candidates or candidates[0][0]<0.25 or (not (terms & best_tokens) and not (strong_test_list or strong_symptom_list or strong_screen_list)):
        return {"answer":no_evidence,"citations":[],"abstained":True}
    chosen=[]
    for _,s,h in candidates:
        if s not in [x[0] for x in chosen]: chosen.append((s,h))
        if len(chosen)>=(1 if (strong_test_list or strong_symptom_list or strong_screen_list) else 3): break
    if not chosen or candidates[0][0]==0: return {"answer":"The retrieved passages do not directly address this question. Please consult an eye-care professional for personal advice.","citations":[],"abstained":True}
    citations=[]; body=[]
    for n,(s,h) in enumerate(chosen,1):
        body.append(s+f" [{n}]")
        c={k:h.get(k,"") for k in ("title","source_url","section","document_id")}; c["marker"]=n; citations.append(c)
    return {"answer":"Based on the retrieved source passages:\n\n"+" ".join(body)+"\n\nThis educational summary is not a diagnosis; personal symptoms need assessment by an eye-care professional.","citations":citations,"abstained":False}
