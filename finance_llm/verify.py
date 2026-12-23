"""Offline validation: check frozen hashes, split isolation, GRPO and RAG coverage."""
from collections import Counter, defaultdict
from .common import DATA, REFUSAL, training_messages, norm, read_jsonl, iter_jsonl, sha256, uid, write_json
from .metrics import grpo_reward, numeric
from .prepare import isolate
import json

def main():
    manifest=json.loads((DATA/"manifest.json").read_text())
    for name,record in manifest["files"].items():
        path=DATA/name
        assert path.stat().st_size==record["bytes"] and sha256(path)==record["sha256"],name
    sets={s:read_jsonl(DATA/(s+".jsonl")) for s in ("cpt","sft","grpo","finance_validation","finance_test","general_test","unanswerable_test")}
    expected={"sft":10000,"grpo":2000,"finance_validation":300,"finance_test":1000,
              "general_test":500,"unanswerable_test":40}
    for k,v in expected.items():assert len(sets[k])==v,(k,len(sets[k]))
    for key,rows in sets.items():assert len({r["id"] for r in rows})==len(rows),key
    val=sets["finance_validation"]; test=sets["finance_test"]; ev=val+test
    for k in ("sft","grpo"):
        assert len(isolate(sets[k],ev))==len(sets[k]),k
    assert len(isolate(val,test))==len(val)
    assert not ({r["id"] for r in sets["sft"]}&{r["id"] for r in sets["grpo"]})
    sft,grpo=sets["sft"],sets["grpo"]
    assert not {r["document_id"] for r in sft} & {r["document_id"] for r in grpo}
    assert not {uid(r["context"]) for r in sft} & {uid(r["context"]) for r in grpo}
    assert not {norm(r["question"]) for r in sft} & {norm(r["question"]) for r in grpo}
    assert not {norm(r["question"]) for r in sft+grpo} & {norm(r["question"]) for r in sets["general_test"]+sets["unanswerable_test"]}
    assert all(r["messages"]==training_messages(r,True) for r in sft)
    assert all(r["prompt"]==training_messages(r) for r in grpo)
    assert sum(r["messages"][-1]["content"]=="Final answer: INSUFFICIENT_EVIDENCE" for r in sft)==750
    assert sum(r["dataset"]=="GSM8K" and r["split"]=="train" and bool(r["reasoning"]) for r in sft)==750
    sources={r["document_id"]:r["text"] for r in sets["cpt"]}
    for r in sft+grpo:
        if r.get("construction")=="withheld_figures":
            assert r["context"] in sources[r["document_id"]] and not any(c.isdigit() for c in r["context"])
        if r.get("construction")=="absent_period":
            assert r["evidence"]["absent_year"] not in r["context"] and r["evidence"]["absent_year"] in r["question"]
    assert not ({r["group"] for r in sets["cpt"]}&{r["group"] for r in ev})
    assert not ({uid(r["text"]) for r in sets["cpt"]}&{uid(r["context"]) for r in ev})
    grpo_ans=[r for r in grpo if r.get("answerable",True) is not False]
    grpo_unans=[r for r in grpo if r.get("answerable",True) is False]
    assert len(grpo_ans)==1800 and len(grpo_unans)==200,(len(grpo_ans),len(grpo_unans))
    assert Counter(r.get("construction") for r in grpo_unans)==Counter({"absent_period":100,"withheld_figures":100})
    assert not ({norm(r["question"]) for r in grpo_ans}&{norm(r["question"]) for r in grpo_unans})
    assert all(r["document_id"] in sources for r in grpo)
    for r in grpo_ans:
        a=json.loads(r["ground_truth"])
        assert numeric(a[0] if isinstance(a,list) and len(a)==1 else a) is not None
    for r in grpo_unans:
        assert r["answer"]==REFUSAL and json.loads(r["ground_truth"])==REFUSAL and r.get("unit","")==""
    assert grpo_reward(
        ["Final answer: 7","Final answer: 999","Final answer: INSUFFICIENT_EVIDENCE"],
        [json.dumps(7)]*3,[""]*3,answerable=[True]*3)==[1.0,0.0,0.0]
    assert grpo_reward(
        ["Final answer: INSUFFICIENT_EVIDENCE","Final answer: 999","Final answer: INSUFFICIENT_EVIDENCE\nEstimate: $50"],
        [json.dumps(REFUSAL)]*3,[""]*3,answerable=[False]*3)==[1.0,0.0,0.0]
    for r in sets["unanswerable_test"]:
        assert r["answerable"] is False and norm(r["evidence"]["absent_identifier"]) not in norm(r["context"])
    formal_ids={r["id"] for rows in sets.values() for r in rows}
    for name in ("smoke_general","smoke_unanswerable"):
        probes=read_jsonl(DATA/(name+".jsonl"))
        assert len(probes)==12 and not {r["id"] for r in probes} & formal_ids
    assert not {norm(r["question"]) for r in read_jsonl(DATA/"smoke_general.jsonl")} & {
        norm(r["question"]) for r in sets["sft"]+sets["general_test"]}
    coverage=defaultdict(set); chunks=0
    for x in iter_jsonl(DATA/"rag_corpus.jsonl"):
        assert set(x)=={"chunk","document_id","page","text","source"} and x["text"].strip()
        coverage[x["document_id"]].add(x["page"]);chunks+=1
    assert all(r["document_id"] in coverage for r in ev)
    fb=[r for r in test if r["dataset"]=="FinanceBench"]
    assert len(fb)==150
    assert all(e["evidence_page_num"] in coverage["financebench:"+e["doc_name"]] for r in fb for e in r["evidence"])
    report={"status":"PASS","row_counts":{k:len(v) for k,v in sets.items()},"rag_chunks":chunks,
            "rag_documents":len(coverage),"financebench_question_count":len(fb),
            "sft_recipe":manifest["sft_recipe"],"refusal_types":manifest["refusal_types"],
            "grpo_recipe":manifest["grpo_recipe"],"grpo_refusal_types":manifest["grpo_refusal_types"],
            "checks":["SFT/GRPO disjoint documents, contexts, questions", "message rendering and refusal construction","sha256","unique ids","cross-split group, doc, question and context isolation",
                      "CPT group/text isolation","SFT/GRPO example disjointness","GRPO 90% numeric + 10% refusal mix and reward sanity",
                      "controlled unanswerable identifiers absent","all held-out retrieval docs and gold pages present"]}
    write_json(DATA/"verification.json",report)
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()

