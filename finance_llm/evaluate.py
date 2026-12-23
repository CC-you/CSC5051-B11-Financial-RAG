"""Deterministic held-out inference, domain/general scores, refusal and retrieval diagnostics."""
from __future__ import annotations
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from .common import DATA, finance_messages, general_messages, read_jsonl, sample, sha256, write_json, write_jsonl
from .metrics import final_answer, is_refusal, score, refusal_flags, relaxed_numeric
from .eval_progress import Progress, batches, generated_span
from .answers import SCORER_VERSION
from .artifacts import adapter_signature, mark_evaluation_complete, implementation_hashes
from .modeling import chat_tokens, fit_context, load_config, load_model
from .retrieval import Retrieval

def mean(xs):
    return sum(xs)/len(xs) if xs else None

def evaluate(model, tokenizer, cfg, rows, mode, retrieval=None, progress=None, count_ids=()):
    import torch
    import re
    results=[]
    inputs=[]
    for row in rows:
        retrieved=[]; truncated=False
        if row["dataset"] in ("MMLU","GSM8K"):
            messages=general_messages(row)
        else:
            if row.get("answerable") is False:
                context=row["context"]
            elif mode=="oracle":
                context=row["context"]
            elif mode=="rag":
                retrieved=retrieval.search(row["document_id"],row["question"],cfg["eval"]["rag_top_k"])
                context="\n\n".join("[Source "+x["document_id"]+
                        (" page "+str(x["page"]+1) if x["page"] is not None else "")+"]\n"+x["text"] for x in retrieved)
            else:
                context=None
            messages,truncated=fit_context(row,context,tokenizer,cfg["eval"]["max_prompt_tokens"],cfg["eval"].get("include_unit_hint",False))
        ids=chat_tokens(tokenizer,messages,True)
        if len(ids)>cfg["eval"]["max_prompt_tokens"]:
            raise ValueError(f"Cannot fit prompt {row['id']}")
        inputs.append((row,ids,retrieved,truncated))
    batch=cfg["eval"]["batch_size"]
    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    for idx, group in enumerate(batches(inputs,batch)):
        cached = progress.read(idx,[x[0]["id"] for x in group]) if progress else None
        if cached is not None:
            results.extend(cached)
            continue
        started = time.perf_counter()
        batch_results = []
        width=max(len(x[1]) for x in group)
        input_ids=torch.tensor([[tokenizer.pad_token_id]*(width-len(x[1]))+x[1] for x in group],device=model.device)
        attention_mask=torch.tensor([[0]*(width-len(x[1]))+[1]*len(x[1]) for x in group],device=model.device)
        with torch.inference_mode():
            output=model.generate(input_ids=input_ids,attention_mask=attention_mask,do_sample=False,
                                  max_new_tokens=cfg["eval"]["max_new_tokens"],pad_token_id=tokenizer.pad_token_id)
        for (row,ids,retrieved,truncated),seq in zip(group,output):
            generated,hit_limit=generated_span(seq[width:].tolist(),eos,cfg["eval"]["max_new_tokens"])
            response=tokenizer.decode(generated,skip_special_tokens=True)
            ref=is_refusal(response)
            out={"id":row["id"],"dataset":row["dataset"],"question":row["question"],"document_id":row.get("document_id"),
                 "gold":row["answer"],"unit":row.get("unit",""),"response":response,
                 "parsed_answer":final_answer(response),"refusal":ref,
                 "prompt_tokens":len(ids),"generated_tokens":len(generated),"hit_max_new_tokens":hit_limit,"context_truncated":truncated}
            if row.get("answerable") is False:
                flags=refusal_flags(response,row["question"],row.get("document_id"))
                semantic=flags["semantic_refusal"]
                out.update(flags, score=float(semantic), exact=semantic, kind="unanswerable",
                           hallucination=not semantic, unsupported_final_number=flags["hallucinated_numeric"],
                           category=row.get("category"))
            else:
                out["semantic_refusal"]=refusal_flags(response,row["question"],row.get("document_id"))["semantic_refusal"]
                discrete = row["id"] in count_ids
                out.update(score(response,row["answer"],row.get("unit",""),row["dataset"],row["question"],discrete))
                out["relaxed_numeric"] = relaxed_numeric(response,row["answer"],row.get("unit",""),row["dataset"],row["question"],discrete)
            if retrieved:
                pages={(r["document_id"],r["page"]) for r in retrieved}
                out["retrieved_chunks"]=[{k:r[k] for k in ("chunk","document_id","page","source")} for r in retrieved]
                if row["dataset"]=="FinanceBench":
                    gold_pages={("financebench:"+e["doc_name"],e["evidence_page_num"]) for e in row["evidence"]}
                    out["gold_page_recall"]=len(gold_pages & pages)/len(gold_pages) if gold_pages else None
            batch_results.append(out)
        if progress:
            progress.commit(idx,batch_results,time.perf_counter()-started)
        results.extend(batch_results)
        if idx % 25 == 0:
            print(f"Evaluated {len(results)}/{len(inputs)}",flush=True)
    by_id={r["id"]:r for r in results}
    return [by_id[r["id"]] for r in rows]

def summarize(results):
    by=defaultdict(list)
    for r in results: by[r["dataset"]].append(r)
    summary={}
    for name,rs in by.items():
        s={"count":len(rs),"score":mean([r["score"] for r in rs]),"exact_accuracy":mean([float(r["exact"]) for r in rs]),
           "refusal_rate":mean([float(r["refusal"]) for r in rs]),
           "truncated_contexts":sum(r["context_truncated"] for r in rs)}
        numeric=[r for r in rs if r["kind"]=="numeric"]
        if numeric: s["numeric_exact_accuracy"]=mean([float(r["exact"]) for r in numeric])
        loose=[r["relaxed_numeric"] for r in rs if r.get("relaxed_numeric") is not None]
        if loose:
            s["relaxed_numeric_accuracy"]=mean(loose)
            s["relaxed_numeric_count"]=len(loose)
        s["hit_max_new_tokens_rate"]=mean([r["hit_max_new_tokens"] for r in rs])
        recall=[r["gold_page_recall"] for r in rs if r.get("gold_page_recall") is not None]
        if recall: s["mean_gold_page_recall"]=mean(recall)
        if rs and all(r["kind"]=="unanswerable" for r in rs):
            for key in ("strict_refusal","semantic_refusal","hallucinated_numeric"):
                s[key+"_rate"]=mean([r[key] for r in rs])
            s["hallucination_rate"]=mean([float(r["hallucination"]) for r in rs])
            s["unsupported_final_number_rate"]=mean([float(r["unsupported_final_number"]) for r in rs])
        summary[name]=s
    domain=[r for r in results if r["dataset"] in {"FinQA","TAT-QA","FinanceBench"}]
    general=[r for r in results if r["dataset"] in {"MMLU","GSM8K"}]
    unanswerable=[r for r in results if r["kind"]=="unanswerable"]
    return {"domain_score":mean([r["score"] for r in domain]),
            "domain_exact_accuracy":mean([float(r["exact"]) for r in domain]),
            "answerable_refusal_rate":mean([float(r["refusal"]) for r in domain]),
            "answerable_semantic_refusal_rate":mean([r["semantic_refusal"] for r in domain]),
            "general_accuracy":mean([float(r["exact"]) for r in general]),
            "hallucination_rate":mean([float(r["hallucination"]) for r in unanswerable]),
            "semantic_refusal_rate":mean([r["semantic_refusal"] for r in unanswerable]),
            "strict_refusal_rate":mean([r["strict_refusal"] for r in unanswerable]),
            "hallucinated_numeric_rate":mean([r["hallucinated_numeric"] for r in unanswerable]),
            "unsupported_final_number_rate":mean([float(r["unsupported_final_number"]) for r in unanswerable]),
            "by_dataset":summary}

def write_evaluation_outputs(out,results,rows,metrics):
    """Write all products first; publish the completion marker last."""
    out=Path(out)
    metrics={**metrics,"scoring_version":SCORER_VERSION}
    write_jsonl(out/"predictions.jsonl",results)
    def write_review(name,fields,entries):
        final=out/name
        tmp=final.with_suffix(final.suffix+".tmp")
        with tmp.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(entries)
        tmp.replace(final)
    write_review("financebench_manual_review.csv",
                 ["id","question","gold","response","automatic_score","human_score_0_or_1","notes"],
                 ({**{k:r[k] for k in ("id","question","gold","response")},"automatic_score":r["score"]}
                  for r in results if r["dataset"]=="FinanceBench"))
    excerpts={r["id"]:r["context"] for r in rows if r.get("answerable") is False}
    write_review("unanswerable_manual_review.csv",
                 ["id","question","response","excerpt","automatic_nonrefusal","human_hallucination_0_or_1","notes"],
                 ({**{k:r[k] for k in ("id","question","response")},"excerpt":excerpts[r["id"]],
                   "automatic_nonrefusal":int(r["hallucination"])}
                  for r in results if r["kind"]=="unanswerable"))
    write_json(out/"metrics.json",metrics)
    mark_evaluation_complete(out)
    return metrics

def eval_files(split,smoke):
    if smoke:
        names=["finance_validation.jsonl"]
        if split=="test":
            names.extend(["smoke_general.jsonl","smoke_unanswerable.jsonl"])
    else:
        names=["finance_"+split+".jsonl"]
        if split=="test":
            names.extend(["general_test.jsonl","unanswerable_test.jsonl"])
    return [DATA/name for name in names]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--mode",choices=["closed","rag","oracle"],required=True)
    p.add_argument("--split",choices=["validation","test"],required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--adapter")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    import torch
    from transformers import set_seed
    cfg=load_config(args.config)
    out=Path(args.out).resolve()
    if (out/"evaluation_complete.json").exists(): raise SystemExit("Evaluation already published")
    out.mkdir(parents=True,exist_ok=True)
    set_seed(cfg["seed"])
    files=eval_files(args.split,args.smoke)
    groups=[read_jsonl(f) for f in files]
    if args.smoke: groups=[g if f.name=="smoke_unanswerable.jsonl" else sample(g,4,cfg["seed"]) for g,f in zip(groups,files)]
    rows=[r for g in groups for r in g]
    identity = {"config":cfg, "mode":args.mode, "split":args.split, "smoke":args.smoke,
                "scorer":SCORER_VERSION, "adapter":adapter_signature(args.adapter),
                "implementation":implementation_hashes(),"torch":str(torch.__version__),
                "cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),
                "manifest":sha256(DATA/"manifest.json"),"ids":[r["id"] for r in rows]}
    progress = Progress(out/"progress",identity)
    count_ids={r["id"] for r in read_jsonl(DATA/"discrete_counts.jsonl")}
    index_start=time.perf_counter()
    retrieval=Retrieval(DATA/"rag_corpus.jsonl",
         [r["document_id"] for r in groups[0]], cfg["eval"].get("retrieval_scope","document")) if args.mode=="rag" else None
    index_seconds=time.perf_counter()-index_start
    load_start=time.perf_counter()
    model,tokenizer,_=load_model(cfg,args.adapter)
    load_seconds=time.perf_counter()-load_start
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    results=evaluate(model,tokenizer,cfg,rows,args.mode,retrieval,progress,count_ids)
    torch.cuda.synchronize()
    elapsed=progress.seconds
    metrics=summarize(results)
    metrics.update(mode=args.mode,split=args.split,smoke=args.smoke,adapter=args.adapter,
                   adapter_signature=adapter_signature(args.adapter),model_id=cfg["model_id"],
                   revision=cfg["model_revision"],count=len(rows),index_load_seconds=index_seconds,
                   model_load_seconds=load_seconds,inference_seconds=elapsed,gpu_hours_inference=elapsed/3600,
                   session_inference_wall_seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(0),
                   prompt_tokens=sum(r["prompt_tokens"] for r in results),
                   generated_tokens=sum(r["generated_tokens"] for r in results),
                   input_sha256={f.name:sha256(f) for f in files})
    metrics=write_evaluation_outputs(out,results,rows,metrics)
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=="__main__":main()

