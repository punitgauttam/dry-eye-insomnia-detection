"""Fetch openly accessible official dry-eye reference pages and extract text.

Uses normal TLS validation, conservative timeouts/retries, and a 1.2 s delay.
Raw HTML is retained unchanged under data/raw/rag_documents/.
"""
from __future__ import annotations
import csv, hashlib, html, re, sys, time
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/"data"/"raw"/"rag_documents"; CLEAN=ROOT/"data"/"processed"/"rag_documents"
MANIFEST=ROOT/"data"/"processed"/"rag_document_manifest.csv"
SOURCES=[
 ("nei_dry_eye","National Eye Institute | Dry Eye","https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/dry-eye","National Eye Institute"),
 ("nei_causes","National Eye Institute | Causes of Dry Eye","https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/dry-eye/causes-dry-eye","National Eye Institute"),
 ("medline_dry_eye","MedlinePlus Medical Encyclopedia | Dry eye syndrome","https://medlineplus.gov/ency/article/000426.htm","U.S. National Library of Medicine, MedlinePlus"),
 ("medline_schirmer","MedlinePlus Medical Encyclopedia | Schirmer test","https://medlineplus.gov/ency/article/003501.htm","U.S. National Library of Medicine, MedlinePlus"),
 ("tfos_definition","TFOS DEWS II | Definition and classification","https://www.tfosdewsreport.org/report-definition_and_classification/48_36/en/","Tear Film & Ocular Surface Society"),
 ("tfos_diagnostics","TFOS DEWS II | Diagnostic Methodology","https://www.tfosdewsreport.org/report-diagnostic_methodology/131_36/en/","Tear Film & Ocular Surface Society"),
 ("tfos_management","TFOS DEWS II | Management and Therapy","https://www.tfosdewsreport.org/report-management_and_therapy/147_36/en/","Tear Film & Ocular Surface Society"),
 ("tfos_tear_film","TFOS DEWS II | Tear Film","https://www.tfosdewsreport.org/report-tear_film/82_36/en/","Tear Film & Ocular Surface Society"),
 ("tfos_pathophysiology","TFOS DEWS II | Pathophysiology","https://www.tfosdewsreport.org/report-pathophysiology/106_36/en/","Tear Film & Ocular Surface Society"),
]
class TextExtractor(HTMLParser):
    SKIP={"script","style","nav","header","footer","aside","svg","noscript"}
    BLOCK={"p","div","section","article","h1","h2","h3","h4","h5","li","br","tr"}
    def __init__(self): super().__init__(); self.skip=0; self.out=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag in self.SKIP or attrs.get("role") in {"navigation","banner","contentinfo"} or any(x in (attrs.get("class") or "").lower() for x in ("cookie","breadcrumb","social-links")): self.skip+=1
        if not self.skip and tag in self.BLOCK: self.out.append("\n")
    def handle_endtag(self,tag):
        if tag in self.SKIP and self.skip: self.skip-=1
        if not self.skip and tag in self.BLOCK: self.out.append("\n")
    def handle_data(self,data):
        if not self.skip: self.out.append(data)

def extract(data):
    try:
        from bs4 import BeautifulSoup
        soup=BeautifulSoup(data,"html.parser")
        for node in soup.select("script,style,nav,header,footer,aside,noscript,[role=navigation],[role=banner],[role=contentinfo],.cookie,.breadcrumb,.social-links"): node.decompose()
        root=soup.select_one("main") or soup.select_one("article") or soup.body or soup
        chunks=[]
        for node in root.find_all(["h1","h2","h3","h4","p","li"]):
            t=" ".join(node.get_text(" ",strip=True).split())
            if t: chunks.append(("#"*(int(node.name[1])+1)+" " if node.name.startswith("h") else "")+t)
        text="\n\n".join(chunks)
        title=(soup.title.get_text(" ",strip=True) if soup.title else "")
        canonical=soup.find("link",rel="canonical")
        return title,text,(canonical.get("href") if canonical else "")
    except ImportError:
        source=data.decode("utf-8",errors="replace")
        title_match=re.search(r"<title[^>]*>(.*?)</title",source,re.I|re.S)
        canonical_match=re.search(r"<link[^>]+rel=[\"']canonical[\"'][^>]+href=[\"']([^\"']+)",source,re.I)
        main=re.search(r"<(?:main|article)\b[^>]*>(.*?)</(?:main|article)\s*>",source,re.I|re.S)
        fragment=main.group(1) if main else source
        fragment=re.sub(r"<(script|style|noscript)\b[^>]*>.*?</\1\s*>"," ",fragment,flags=re.I|re.S)
        fragment=re.sub(r"<h([1-6])\b[^>]*>\s*",lambda m:"\n\n"+"#"*int(m.group(1))+" ",fragment,flags=re.I)
        fragment=re.sub(r"</h[1-6]\s*>|</p\s*>|</li\s*>|</section\s*>|</div\s*>","\n",fragment,flags=re.I)
        fragment=re.sub(r"<li\b[^>]*>","\n"+chr(0x2022)+" ",fragment,flags=re.I)
        text=html.unescape(re.sub(r"<[^>]+>"," ",fragment))
        text="\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
        return html.unescape(title_match.group(1)).strip() if title_match else "",text,canonical_match.group(1) if canonical_match else ""

def repair_mojibake(value):
    pairs={chr(0xE2)+chr(0x20AC)+chr(0xA2):chr(0x2022),chr(0xE2)+chr(0x20AC)+chr(0x2122):"'",chr(0xE2)+chr(0x20AC)+chr(0x201C):"—",chr(0xC3)+chr(0xB6):"ö",chr(0xC3)+chr(0xA9):"é"}
    for bad,good in pairs.items(): value=value.replace(bad,good)
    return value

UA="DryEyeAIRAGResearch/1.0 (educational research; contact: project maintainers)"
_ROBOTS={}
def robots_allowed(url):
    p=urlsplit(url); origin=urlunsplit((p.scheme,p.netloc,"/robots.txt","",""))
    if origin not in _ROBOTS:
        rp=RobotFileParser(origin)
        try: rp.read()
        except Exception as e: return False,f"Could not verify robots.txt: {e}"
        _ROBOTS[origin]=(rp,None)
    rp,_=_ROBOTS[origin]
    return rp.can_fetch(UA,url),"Disallowed by robots.txt"

def fetch(url):
    permitted,reason=robots_allowed(url)
    if not permitted: raise PermissionError(reason)
    req=Request(url,headers={"User-Agent":UA,"Accept":"text/html,application/xhtml+xml"})
    for attempt in range(3):
        try:
            with urlopen(req,timeout=25) as r:
                ctype=r.headers.get("Content-Type","")
                if "html" not in ctype.lower(): raise ValueError(f"Unexpected content type: {ctype}")
                return r.read(8_000_000),r.geturl(),r.headers.get("Last-Modified","")
        except HTTPError as e:
            if e.code not in {408,429,500,502,503,504} or attempt==2: raise
        except (URLError,TimeoutError):
            if attempt==2: raise
        time.sleep(0.8*(attempt+1))

def main():
    RAW.mkdir(parents=True,exist_ok=True); CLEAN.mkdir(parents=True,exist_ok=True); MANIFEST.parent.mkdir(parents=True,exist_ok=True)
    fields=["document_id","title","source_url","canonical_source_url","publisher","publication_or_update_date","retrieval_date","document_type","local_file_path","raw_file_path","extraction_status","content_length","content_hash","license_notes","failure_reason"]
    rows=[]; failures=[]; hashes={}
    for i,(docid,title,url,pub) in enumerate(SOURCES):
        row={k:"" for k in fields}; row.update(document_id=docid,title=title,source_url=url,publisher=pub,retrieval_date=date.today().isoformat(),document_type="HTML",license_notes="Public webpage; retain attribution and check publisher terms before redistribution.")
        try:
            data,actual,lastmod=fetch(url)
            title0,text,canonical=extract(data); title0=repair_mojibake(title0); text=repair_mojibake(text)
            text=re.sub(r"\n\s*\n\s*\n+","\n\n",text).strip()
            text=re.sub(r"(?i)Print this Page\s*", "", text)
            text=re.sub(r"(?i)On this page:\s*Symptoms\s*Risk\s*Causes\s*Diagnosis\s*Treatment\s*Resources\s*", "", text)
            text=re.sub(r"(?im)^Learn how to cite this page\s*$", "", text)
            if len(text)<400: raise ValueError(f"Extracted content too short ({len(text)} chars), likely blocked or navigation-only")
            raw=RAW/f"{docid}.html"; raw.write_bytes(data)
            if actual: row["source_url"]=actual
            if title0: row["title"]=title0
            if canonical: row["canonical_source_url"]=canonical
            page_html=data.decode("utf-8",errors="replace")
            updated=re.search(r"(?:last\s+updated|updated)\s*:?\s*([A-Z][a-z]+\s+\d{1,2},\s*\d{4})",text,re.I) or re.search(r"(?:last\s+updated|updated)\s*:?\s*([A-Z][a-z]+\s+\d{1,2},\s*\d{4})",page_html,re.I)
            reviewed=re.search(r"Review Date\s+(\d{1,2}/\d{1,2}/\d{4})",text,re.I)
            row["publication_or_update_date"]=(updated.group(1) if updated else reviewed.group(1) if reviewed else lastmod)
            row["content_length"]=str(len(text)); row["content_hash"]=hashlib.sha256(text.encode()).hexdigest()
            row["raw_file_path"]=str(raw.relative_to(ROOT)); clean=CLEAN/f"{docid}.txt"
            clean.write_text(f"# {row['title']}\n\nSource: {row['source_url']}\nPublisher: {pub}\n\n{text}\n",encoding="utf-8")
            row["local_file_path"]=str(clean.relative_to(ROOT)); row["extraction_status"]="duplicate" if row["content_hash"] in hashes else "success"
            if row["content_hash"] in hashes: row["failure_reason"]="Exact text duplicate of "+hashes[row["content_hash"]]
            else: hashes[row["content_hash"]]=docid
            print(f"OK {docid}: {len(text):,} chars ({row['extraction_status']})")
        except Exception as e:
            row["extraction_status"]="failed"; row["failure_reason"]=f"{type(e).__name__}: {e}"; failures.append((docid,row["failure_reason"]))
            print(f"FAIL {docid}: {row['failure_reason']}",file=sys.stderr)
        rows.append(row)
        if i<len(SOURCES)-1: time.sleep(1.2)
    with MANIFEST.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    ok=[r for r in rows if r["extraction_status"]=="success"]
    print(f"\nAcquisition report: {len(ok)} unique extracted; {sum(r['extraction_status']=='duplicate' for r in rows)} duplicates; {len(failures)} failures; {sum(int(r['content_length'] or 0) for r in ok):,} text chars. Manifest: {MANIFEST}")
    if failures: print("Failures: "+"; ".join(f"{a}: {b}" for a,b in failures))
    return 0 if ok else 2
if __name__=="__main__": raise SystemExit(main())
