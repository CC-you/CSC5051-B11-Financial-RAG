"""Rescore immutable v2 generations. No model inference and no changes to v2."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .common import DATA, REFUSAL, read_jsonl, write_json, sha256
from .answers import format_answer
from .metrics import refusal_flags, score, relaxed_numeric


def review(project):
    data = project/"data/experiment"
    run = project/"runs/a100_qwen7b_v2"
    for name, meta in json.loads((data/"manifest.json").read_text())["files"].items():
        if sha256(data/name) != meta["sha256"]:
            raise ValueError(f"Frozen data mismatch: {name}")
    sft = read_jsonl(data/"sft.jsonl")
    grpo = read_jsonl(data/"grpo.jsonl")
    docs = {r["document_id"] for r in sft}
    count_ids = {r["id"] for r in read_jsonl(DATA/"discrete_counts.jsonl")}
    report = {"v2_sft": dict(Counter(r["dataset"] for r in sft)),
              "sft_refusal_targets": sum(REFUSAL in r["messages"][-1]["content"] for r in sft),
              "overlapping_grpo_rows": sum(r["document_id"] in docs for r in grpo),
              "sft_final_render_mismatch": sum(r["messages"][-1]["content"].split("Final answer: ")[-1] != format_answer(r["answer"],r["unit"]) for r in sft)}
    logs = json.loads((run/"sft_grpo/02_grpo/stage_metrics.json").read_text())["log_history"]
    intervals = [r for r in logs if "frac_reward_zero_std" in r]
    report["grpo"] = {"logged_intervals":len(intervals),"mean_frac_reward_zero_std":mean(r["frac_reward_zero_std"] for r in intervals),
                      "logged_zero_grad_norm":sum(r["grad_norm"]==0 for r in intervals)}
    results = {}
    for path in sorted((run/"eval").glob("*/*/predictions.jsonl")):
        rows = read_jsonl(path)
        folder = path.parent
        marker = json.loads((folder/"evaluation_complete.json").read_text())
        if marker["prediction_sha256"] != sha256(path) or marker["count"] != len(rows):
            raise ValueError(f"Invalid historical predictions: {path}")
        finance, previous, loose = [], [], {}
        strict, semantic, numbers, flips = [], [], [], []
        for r in rows:
            if r["kind"]=="unanswerable":
                flags=refusal_flags(r["response"],r["question"],r.get("document_id"))
                strict.append(flags["strict_refusal"])
                semantic.append(flags["semantic_refusal"])
                numbers.append(flags["hallucinated_numeric"])
            else:
                arguments=(r["response"],r["gold"],r["unit"],r["dataset"],r["question"],r["id"] in count_ids)
                result=score(*arguments)
                if r["dataset"] not in {"GSM8K","MMLU"}:
                    finance.append(result["score"])
                    previous.append(r["score"])
                if result["score"] != r["score"]:
                    flips.append(r["id"])
                aux=relaxed_numeric(*arguments)
                if aux is not None:
                    loose.setdefault(r["dataset"],[]).append((aux,result["exact"]))
        results[str(folder.relative_to(run/"eval"))] = {
            "n":len(rows),"sha256":marker["prediction_sha256"],"v2_domain_score":mean(previous),
            "v3_rescored_domain":mean(finance),"changed_scores":flips,
            "refusal_n":len(strict),"strict":sum(strict),"semantic":sum(semantic),
            "numeric_claims":sum(numbers),"numeric_diagnostic":{
                k:{"n":len(v),"relaxed_correct":sum(x for x,_ in v),"strict_correct":sum(y for _,y in v)}
                for k,v in loose.items()}}
    report["predictions"]=results
    def general(route):
        return {r["id"]:r for r in read_jsonl(run/"eval/test"/route/"predictions.jsonl") if r["dataset"] in {"GSM8K","MMLU"}}
    a,b=general("base"),general("base_rag")
    report["base_vs_base_rag_general"]={"n":len(a),"changed_text":sum(a[i]["response"]!=b[i]["response"] for i in a),
                                        "changed_score":sum(a[i]["score"]!=b[i]["score"] for i in a)}
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--v2-project",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    write_json(args.out,review(args.v2_project))
