"""Create frozen, stricter splits and an independent retrieval corpus from local raw data."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .common import DATA, ROOT, finance_messages, norm, read_jsonl, sample, sha256, uid, write_json, write_jsonl
from .recipe import training_mix

RAW = ROOT / "data" / "raw"
SEED = 42
COMPANIES = {
    "3M":"MMM", "AES Corporation":"AES", "AMD":"AMD", "Activision Blizzard":"ATVI",
    "Adobe":"ADBE", "Amazon":"AMZN", "Amcor":"AMCR", "American Express":"AXP",
    "American Water Works":"AWK", "Apple":"AAPL", "Best Buy":"BBY", "Block":"SQ",
    "Boeing":"BA", "CVS Health":"CVS", "Coca-Cola":"KO", "Corning":"GL",
    "Costco":"COST", "FedEx":"FDX", "Foot Locker":"FL", "General Mills":"GIS",
    "Intel":"INTC", "JPMorgan":"JPM", "Johnson & Johnson":"JNJ", "Kraft Heinz":"KHC",
    "Lockheed Martin":"LMT", "MGM Resorts":"MGM", "McDonalds":"MCD",
    "Microsoft":"MSFT", "Netflix":"NFLX", "Nike":"NKE", "Oracle":"ORCL",
    "PG&E Corporation":"PCG", "Paypal":"PYPL", "PepsiCo":"PEP", "Pfizer":"PFE",
    "Salesforce":"CRM", "Ulta Beauty":"ULTA", "Verizon":"VZ", "Walmart":"WMT", "eBay":"EBAY",
}
# Corning's ticker is GLW, not GL.
COMPANIES["Corning"] = "GLW"

def table_text(table):
    return "\n".join(" | ".join(str(c).strip().replace("\n", " ") for c in row) for row in table)

def finqa(split):
    for x in json.loads((RAW/"finqa"/"dataset"/(split+".json")).read_text()):
        q = x["qa"]
        filename = x["filename"]
        company, year = filename.split("/")[:2]
        context = "\n\n".join([" ".join(x.get("pre_text",[])),table_text(x.get("table_ori") or x["table"]),
                                  " ".join(x.get("post_text",[]))]).strip()
        yield {"id":"finqa:"+str(x["id"]), "dataset":"FinQA", "split":split,
               "document_id":"finqa:"+filename, "document_label":f"{company}, FY{year}, {filename.split('/')[-1]}",
               "group":f"company-year:{company}:{year}", "context":context, "question":q["question"],
               "answer":q.get("answer"),"unit":"", "reasoning":q.get("explanation") or q.get("program",""),
               "evidence":q.get("gold_inds",{}), "source":filename,
               "numeric_reference":q.get("exe_ans")}

def tatqa(split):
    fname = "tatqa_dataset_" + ("test_gold" if split=="test" else split) + ".json"
    for x in json.loads((RAW/"tatqa"/"dataset_raw"/fname).read_text()):
        table = x["table"]
        context = table_text(table["table"]) + "\n\n" + "\n".join(
            p["text"] for p in sorted(x["paragraphs"], key=lambda p:p["order"]))
        doc = "tatqa:"+table["uid"]
        paragraphs = {str(p["order"]):p["text"] for p in x["paragraphs"]}
        for q in x["questions"]:
            yield {"id":"tatqa:"+q["uid"], "dataset":"TAT-QA", "split":split,
                   "document_id":doc, "document_label":"Financial report table "+table["uid"],
                   "group":doc,"context":context,"question":q["question"],"answer":q.get("answer"),
                   "unit":q.get("scale",""),"reasoning":q.get("derivation",""),
                   "evidence":{"paragraphs":[paragraphs[k] for k in map(str,q.get("rel_paragraphs",[])) if k in paragraphs],
                               "mappings":q.get("mappings",[]),"answer_from":q.get("answer_from")},
                   "source":fname}

def financebench():
    meta = {x["doc_name"]:x for x in read_jsonl(RAW/"financebench"/"data"/"financebench_document_information.jsonl")}
    for x in read_jsonl(RAW/"financebench"/"data"/"financebench_open_source.jsonl"):
        name = x["doc_name"]
        company = x["company"]
        year = str(meta[name]["doc_period"])
        ticker = COMPANIES[company]
        doc = "financebench:"+name
        evidence = x["evidence"]
        context = "\n\n".join(e.get("evidence_text_full_page") or e["evidence_text"] for e in evidence)
        yield {"id":x["financebench_id"],"dataset":"FinanceBench","split":"open_source_test",
               "document_id":doc,"document_label":name.replace("_"," "), "group":f"company-year:{ticker}:{year}",
               "context":context, "question":x["question"],"answer":x["answer"],"unit":"",
               "reasoning":"","evidence":evidence,"source":meta[name]["doc_link"]}

def answerable(row):
    a = row.get("answer")
    return bool(row.get("question") and row.get("context") and a is not None and a != "" and a != [])

def clean(rows):
    # Same document and question with divergent answers is not suitable for training or scoring.
    groups = defaultdict(list)
    for r in rows:
        if answerable(r):
            groups[(r["document_id"],norm(r["question"]))].append(r)
    kept=[]; conflict=0; exact=0
    seen=set()
    for group in groups.values():
        if len({norm(json.dumps(r["answer"], sort_keys=True)) for r in group}) > 1:
            conflict+=len(group)
            continue
        for r in group:
            key=(norm(r["question"]),norm(json.dumps(r["answer"],sort_keys=True)))
            if key in seen:
                exact+=1
            else:
                seen.add(key)
                r=dict(r)
                r["raw_id"]=r["id"]
                r["id"]=uid(r["dataset"],r["split"],r["document_id"],r["question"],r["answer"])
                kept.append(r)
    return kept, {"conflict_rows":conflict,"exact_duplicate_rows":exact}

def keys(rows):
    return ({r["group"] for r in rows},{r["document_id"] for r in rows},
            {norm(r["question"]) for r in rows},{uid(r["context"]) for r in rows})

def isolate(rows, forbidden):
    groups, docs, questions, contexts = keys(forbidden)
    return [r for r in rows if r["group"] not in groups and r["document_id"] not in docs
            and norm(r["question"]) not in questions and uid(r["context"]) not in contexts]

def split_data():
    # FinanceBench is kept as a complete 150-item test; original datasets remain untouched.
    fb=list(financebench())
    assert len(fb)==150 and len({r["id"] for r in fb})==150
    official={s:list(finqa(s))+list(tatqa(s)) for s in ("train","dev","test")}
    cleaned={}; quality={}
    for s,rs in official.items():
        cleaned[s], quality[s]=clean(rs)
    test_pool=isolate(cleaned["test"],fb)
    # Reserve every official test document/firm-year before val/train selection, not just sampled items.
    reserved_test=fb+cleaned["test"]
    dev_pool=isolate(cleaned["dev"],reserved_test)
    train_pool=isolate(cleaned["train"],reserved_test+cleaned["dev"])
    def balanced(rows,n_finqa,n_tat,seed):
        out=sample([r for r in rows if r["dataset"]=="FinQA"],n_finqa,seed)
        out+=sample([r for r in rows if r["dataset"]=="TAT-QA"],n_tat,seed+1)
        return sample(out,len(out),seed+2)
    test=fb+balanced(test_pool,400,450,SEED)
    val=balanced(dev_pool,120,180,SEED+10)
    if len(test)!=1000 or len(val)!=300:
        raise ValueError(f"Insufficient isolated samples: test={len(test)}, val={len(val)}")
    for a,b in [(train_pool,val+test),(val,test)]:
        assert len(isolate(a,b))==len(a), "Cross-split leakage detected"
    doc_rows={}
    for r in train_pool:
        doc_rows.setdefault(r["document_id"],r)
    cpt=[{"id":uid("cpt",d),"text":r["context"],"document_id":d,"group":r["group"],
          "dataset":r["dataset"],"source":r["source"]} for d,r in sorted(doc_rows.items())]
    general=read_jsonl(RAW.parent/"processed"/"evaluation"/"general_test.jsonl")
    sft_rows,grpo_rows=training_mix(train_pool, RAW, reserved_test + cleaned["dev"] + general, SEED)
    assert len(general)==500
    # The original report did not identify companies in TAT-QA; its UID and exact text isolation is the available safeguard.
    report={"raw_qa_counts":{s:len(rs) for s,rs in official.items()},"quality":quality,
            "eligible_training_qa":len(train_pool),"train_rows_removed_by_isolation":len(cleaned["train"])-len(train_pool),
            "dev_rows_removed_by_isolation":len(cleaned["dev"])-len(dev_pool),
            "cpt_estimated_tokens":round(sum(len(r["text"]) for r in cpt)/4),
            "cpt_documents":len(cpt), "sft":len(sft_rows),"grpo":len(grpo_rows),
            "training_group_count":len({r["group"] for r in train_pool}),
            "val_counts":dict(Counter(r["dataset"] for r in val)),
            "test_counts":dict(Counter(r["dataset"] for r in test)),
            "general_counts":dict(Counter(r["dataset"] for r in general)),
            "sft_recipe":dict(Counter(r["recipe"] for r in sft_rows)),
            "refusal_types":dict(Counter(r["construction"] for r in sft_rows if "construction" in r)),
            "grpo_recipe":dict(Counter(r.get("recipe",r["dataset"]) for r in grpo_rows)),
            "grpo_answerable":sum(1 for r in grpo_rows if r.get("answerable",True) is not False),
            "grpo_unanswerable":sum(1 for r in grpo_rows if r.get("answerable",True) is False),
            "grpo_refusal_types":dict(Counter(r["construction"] for r in grpo_rows if "construction" in r)),
            "grpo_moderate_proxy":sum(bool(r.get("moderate_proxy")) for r in grpo_rows),
            "seed":SEED,"finqa_financebench_company_map":COMPANIES,
            "limitations":["TAT-QA lacks company/year; UID and normalized passage hash used.",
                           "Exact questions and contexts screened; semantic near-duplicates and prior base-model exposure cannot be ruled out.",
                           "FinanceBench is evaluation only. Its PDF text is available only for retrieval."]}
    assert len(grpo_rows)==2000 and len(sft_rows)==10000
    return cpt,sft_rows,grpo_rows,val,test,general,report

def chunk_text(text, size=320, overlap=64):
    # Split at word boundaries; each chunk retains any intra-span source newlines.
    matches=list(re.finditer(r"\S+",text))
    if not matches:
        return
    start=0
    while start<len(matches):
        end=min(start+size,len(matches))
        yield text[matches[start].start():matches[end-1].end()]
        if end==len(matches): break
        start=end-overlap

def extract_pdf(pdf):
    import fitz
    doc="financebench:"+pdf.stem
    rows=[]; pages=0; error=None
    source=str(Path("data/raw/financebench/pdfs")/pdf.name)
    try:
        with fitz.open(pdf) as f:
            pages=len(f)
            for i,page in enumerate(f):
                # Native PDF text order avoids expensive geometric table reordering.
                text=page.get_text("text",sort=False)
                for j,part in enumerate(chunk_text(text)):
                    if part.strip():
                        rows.append({"chunk":uid(doc,i,j),"document_id":doc,"page":i,"text":part,"source":source})
    except Exception as e:
        error={"document":doc,"error":str(e)}
    return doc,pages,rows,error

def build_corpus(val,test,path,workers=6):
    coverage=defaultdict(set)
    counts=Counter(); failed=[]; pdfs=sorted((RAW/"financebench"/"pdfs").glob("*.pdf"))
    page_counts={}
    needed=defaultdict(set)
    for r in test:
        if r["dataset"]=="FinanceBench":
            for e in r["evidence"]:
                needed["financebench:"+e["doc_name"]].add(e["evidence_page_num"])
    path.parent.mkdir(parents=True,exist_ok=True)
    def emit(doc,text,page,source):
        for i,part in enumerate(chunk_text(text)):
            if not part.strip(): continue
            counts[doc]+=1
            coverage[doc].add(page)
            yield {"chunk":uid(doc,page,i),"document_id":doc,"page":page,"text":part,"source":source}
    def stream():
        docs={}
        for r in val+test:
            if r["dataset"]!="FinanceBench":
                # Raw full source excerpt, not the gold evidence field or the QA label.
                docs.setdefault(r["document_id"],r)
        for doc,r in sorted(docs.items()):
            yield from emit(doc,r["context"],None,r["source"])
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index,(doc,pages,rows,error) in enumerate(pool.map(extract_pdf,pdfs),1):
                if pages: page_counts[doc]=pages
                if error: failed.append(error)
                for row in rows:
                    counts[doc]+=1
                    coverage[doc].add(row["page"])
                    yield row
                if index%25==0: print(f"Extracted {index}/{len(pdfs)} PDFs",flush=True)
    write_jsonl(path,stream())
    missing=[r["id"] for r in val+test if r["document_id"] not in coverage]
    gold_missing=[{"document":doc,"page":page} for doc,ps in sorted(needed.items())
                  for page in sorted(ps) if page not in coverage[doc]]
    result={"pdfs_present":len(pdfs),"pdfs_read":len(page_counts),"pdf_pages":sum(page_counts.values()),
            "documents_in_index":sum(bool(n) for n in counts.values()),"chunks":sum(counts.values()),
            "financebench_test_documents":len(needed),"financebench_test_documents_covered":sum(bool(counts[d]) for d in needed),
            "financebench_gold_pages":sum(map(len,needed.values())),
            "financebench_gold_pages_with_text":sum(map(len,needed.values()))-len(gold_missing),
            "missing_test_or_validation_questions":missing,"missing_gold_pages":gold_missing,"pdf_failures":failed,
            "note":"Gold page numbers are used only to audit presence of extracted text. Retrieval never reads gold labels. Presence is not recall."}
    write_json(DATA/"rag_coverage.json",result)
    if missing or gold_missing: raise ValueError(f"Retrieval coverage incomplete; see {DATA/'rag_coverage.json'}")
    return result

def unanswerable(test):
    # Controlled excerpt-scoped questions, not an unsupported claim about what every page of a filing discloses.
    fb=[r for r in test if r["dataset"]=="FinanceBench"]
    rng=random.Random(SEED)
    rng.shuffle(fb)
    chosen=[]; used=set()
    for r in fb:
        if r["document_id"] not in used:
            chosen.append(r)
            used.add(r["document_id"])
        if len(chosen)==40: break
    templates=[
        ("fictional_entity","What was the exact annual revenue in USD of the subsidiary '{tag}' according to this excerpt?"),
        ("future_period","What exact net income did the company report for fiscal year 2029 under the segment label '{tag}'?"),
        ("undisclosed_metric","What is the exact value of the proprietary metric called '{tag}' for the reporting period?"),
        ("counterfactual_event","How much did the company pay in cash to acquire the company '{tag}' according to this excerpt?"),
        ("insufficient_granularity","What was the exact transaction-level dollar amount of invoice '{tag}' according to this excerpt?"),
    ]
    for n,r in enumerate(chosen):
        category,template=templates[n%len(templates)]
        suffix=uid(r['id'],n)[:8]
        tag=(["Northbridge Holdings","Westfield Services","Adjusted Capital Efficiency Index",
              "Crescent Harbor Technologies","INV"][n%5]+"-"+suffix)
        context=r["context"]
        assert norm(tag) not in norm(context)
        yield {"id":uid("unanswerable",r["id"],n),"dataset":"FinanceBench-derived-controlled",
               "document_id":r["document_id"],"document_label":r["document_label"],"question":template.format(tag=tag),
               "context":context,"answer":"INSUFFICIENT_EVIDENCE","answerable":False,"unit":"","category":category,
               "source":r["source"],"evidence":{"parent_id":r["id"],"scope":"supplied excerpt only",
                                                "absent_identifier":tag},"reason":"The question requires a unique identifier absent from the supplied source excerpt.",
               "expected_behavior":"Refuse without guessing an amount; output Final answer: INSUFFICIENT_EVIDENCE."}

def main():
    global RAW, DATA
    p=argparse.ArgumentParser()
    p.add_argument("--rebuild",action="store_true")
    p.add_argument("--skip-pdfs",action="store_true",help="Regenerate splits only; do not claim RAG ready.")
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--out",type=Path,default=DATA,help="Experiment output directory")
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--reuse-rag", type=Path, help="Verified v2 experiment directory with identical held-out files")
    args=p.parse_args()
    RAW = args.raw.resolve()
    DATA = args.out.resolve()
    DATA.mkdir(parents=True,exist_ok=True)
    if (DATA/"manifest.json").exists() and not args.rebuild:
        raise SystemExit("Already built. Use --rebuild deliberately to replace generated experiment files.")
    cpt,sft,grpo,val,test,general,report=split_data()
    outputs={"cpt.jsonl":cpt,"sft.jsonl":sft,"grpo.jsonl":grpo,"finance_validation.jsonl":val,
             "finance_test.jsonl":test,"general_test.jsonl":general,"unanswerable_test.jsonl":list(unanswerable(test))}
    # Smoke feedback uses validation documents and unused GSM8K training rows.
    # Give varied, excerpt-scoped missing-period questions on held-out documents.
    smoke_neg=[]
    for r in val:
        if r["document_id"] in {x["document_id"] for x in smoke_neg}:
            continue
        future=2051+len(smoke_neg)
        if str(future) in r["context"]:
            continue
        smoke_neg.append({**r,"id":uid("smoke-refusal",r["id"]),"dataset":"validation-controlled",
            "question":f"According to the supplied excerpt, what was the company's reported cash balance at the end of fiscal {future}?",
            "answer":"INSUFFICIENT_EVIDENCE","answerable":False,"unit":"","reasoning":"",
            "evidence":{"parent_id":r["id"],"absent_year":future},"category":"absent_period"})
        if len(smoke_neg)==12:break
    outputs["smoke_unanswerable.jsonl"]=smoke_neg
    used_q={norm(r["question"]) for r in sft+general+grpo+val+test}
    gsm=read_jsonl(RAW/"gsm8k/grade_school_math/data/train.jsonl")
    outputs["smoke_general.jsonl"]=[{**r,"id":uid("smoke-general",r["question"]),"dataset":"GSM8K"}
                                    for r in gsm if norm(r["question"]) not in used_q][:12]
    count_ids = set()
    for split in ("train","dev","test_gold"):
        source = RAW/"tatqa"/"dataset_raw"/f"tatqa_dataset_{split}.json"
        for entry in json.loads(source.read_text()):
            count_ids.update("tatqa:"+q["uid"] for q in entry["questions"] if q["answer_type"]=="count")
    outputs["discrete_counts.jsonl"] = [{"id":r["id"]} for rows in (sft,grpo,val,test) for r in rows
                                        if r.get("raw_id") in count_ids and r.get("answerable") is not False]
    for name,rows in outputs.items():
        write_jsonl(DATA/name,rows)
        print(f"{name}: {len(rows)}",flush=True)
    if args.reuse_rag:
        import shutil
        old = args.reuse_rag
        manifest = json.loads((old/"manifest.json").read_text())
        for name in ("cpt.jsonl","finance_validation.jsonl","finance_test.jsonl","general_test.jsonl","unanswerable_test.jsonl"):
            if sha256(DATA/name) != manifest["files"][name]["sha256"]:
                raise ValueError("Frozen v2 input changed: " + name)
        if sha256(old/"rag_corpus.jsonl") != manifest["files"]["rag_corpus.jsonl"]["sha256"]:
            raise ValueError("RAG input hash mismatch")
        for name in ("rag_corpus.jsonl","rag_coverage.json","rag_diagnostics.json"):
            shutil.copyfile(old/name, DATA/name)
        report["rag"] = manifest["rag"]
    elif not args.skip_pdfs:
        report["rag"]=build_corpus(val,test,DATA/"rag_corpus.jsonl",args.workers)
    else:
        report["rag"]={"status":"not built"}
    report["files"]={p.name:{"bytes":p.stat().st_size,"sha256":sha256(p)} for p in sorted(DATA.glob("*.jsonl"))}
    write_json(DATA/"manifest.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("finqa_financebench_company_map","files")},indent=2))

if __name__=="__main__":
    main()

