"""Measure BM25 evidence-page recall without requiring a GPU or model."""
import time
from .common import DATA, read_jsonl, write_json
from .retrieval import Retrieval

def main():
    rows=[r for r in read_jsonl(DATA/"finance_test.jsonl") if r["dataset"]=="FinanceBench"]
    start=time.perf_counter()
    index=Retrieval(DATA/"rag_corpus.jsonl",[r["document_id"] for r in rows])
    load=time.perf_counter()-start
    scores={}
    for k in (1,4,8):
        values=[]
        for row in rows:
            gold={("financebench:"+e["doc_name"],e["evidence_page_num"]) for e in row["evidence"]}
            predicted={(r["document_id"],r["page"]) for r in index.search(row["document_id"],row["question"],k)}
            values.append(len(gold&predicted)/len(gold))
        scores[str(k)]={"any_gold_page_hit_rate":sum(v>0 for v in values)/len(values),
                        "all_gold_pages_hit_rate":sum(v==1 for v in values)/len(values),
                        "mean_gold_page_recall":sum(values)/len(values)}
    result={"dataset":"FinanceBench","questions":len(rows),"retrieval":"document-scoped BM25",
            "index_load_seconds":load,"top_k":scores,"scope":"retrieval-only; no LLM inference",
            "warning":"Page hit does not prove that the exact supporting span fits the selected chunk."}
    write_json(DATA/"rag_diagnostics.json",result)
    print(result)

if __name__=="__main__":main()

