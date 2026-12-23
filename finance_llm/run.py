"""Run independent budget-matched routes; select the trained winner on validation only."""
from __future__ import annotations
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .common import DATA, ROOT, sha256, write_json
from .answers import SCORER_VERSION
from .artifacts import (FINANCE_REVIEW, MARKER, METRICS, PREDICTIONS, UNANSWERABLE_REVIEW,
                        adapter_signature, archive_partial, complete_eval, complete_train,
                        read_completed_eval, run_config_record)
from .modeling import load_config
from .evaluate import eval_files

TRAIN_ROUTES=("sft","cpt_sft","sft_grpo")
ALL_ROUTES=("base","base_rag",*TRAIN_ROUTES,"best_rag")

def best_rag_source(selection):
    return selection["best_route"]

def read(path):
    return json.loads(Path(path).read_text())

def execute(module,*args):
    cmd=[sys.executable,"-m",module,*map(str,args)]
    print("Running:", " ".join(cmd),flush=True)
    subprocess.run(cmd,cwd=ROOT,check=True)

def ensure_run_config(run,cfg,smoke):
    run.mkdir(parents=True,exist_ok=True)
    path=run/"run_config.json"
    now=run_config_record(cfg,smoke)
    if path.exists() and read(path)!=now:
        raise ValueError("A different config, scorer, data or smoke mode was used for this run. Choose a fresh directory.")
    write_json(path,now)

def plan(cfg):
    b=cfg["budget_minutes"]
    return {"sft":[("sft",b["sft"])],
            "cpt_sft":[("cpt",b["cpt+sft"]["cpt"]),("sft",b["cpt+sft"]["sft"])],
            "sft_grpo":[("sft",b["sft+grpo"]["sft"]),("grpo",b["sft+grpo"]["grpo"])]}

def train_routes(run,config,cfg,smoke,route):
    routes=plan(cfg)
    budgets={k:sum(m for _,m in v) for k,v in routes.items()}
    if len(set(budgets.values()))!=1: raise ValueError(f"Training route budgets must match: {budgets}")
    for name in TRAIN_ROUTES if route=="all" else [route]:
        parent=None
        for i,(stage,minutes) in enumerate(routes[name],1):
            out=run/name/f"{i:02d}_{stage}"
            if complete_train(out):
                print("Reuse finished stage",out)
            else:
                archive_partial(run,out,complete_train)
                args=["--config",config,"--stage",stage,"--out",out,"--minutes",minutes]
                if parent: args+=["--adapter",parent]
                if smoke:args+=["--smoke"]
                execute("finance_llm.train",*args)
                if not complete_train(out):raise RuntimeError(f"Training stage incomplete: {out}")
            parent=out/"adapter"

def adapter_for(run,cfg,route):
    if route in {"base","base_rag"}:return None
    if route=="best_rag":
        route=best_rag_source(read(run/"selection.json"))
    elif route.endswith("_rag") and route[:-4] in TRAIN_ROUTES:
        route=route[:-4]
    stage_list=plan(cfg)[route]
    stage=run/route/f"{len(stage_list):02d}_{stage_list[-1][0]}"
    if not complete_train(stage):
        raise FileNotFoundError(f"Complete training first: {stage}")
    return stage/"adapter"

def eval_expected(cfg,mode,split,smoke,adapter):
    files=[p.name for p in eval_files(split,smoke)]
    manifest=read(DATA/"manifest.json")["files"]
    return {"mode":mode,"split":split,"smoke":bool(smoke),
            "adapter_signature":adapter_signature(adapter),
            "model_id":cfg["model_id"],"revision":cfg["model_revision"],
            "count": (4 if split=="validation" else 20) if smoke else (300 if split=="validation" else 1540),
            "input_sha256":{f:manifest[f]["sha256"] for f in files}}

def evaluate_route(run,config,cfg,route,split,smoke,oracle=False):
    mode="oracle" if oracle else ("rag" if route.endswith("_rag") else "closed")
    output=run/"eval"/("oracle_"+split if oracle else split)/route
    ad=adapter_for(run,cfg,route)
    expected=eval_expected(cfg,mode,split,smoke,ad)
    done=lambda path:complete_eval(path,expected)
    if done(output):
        print("Reuse completed evaluation",output);return
    if not (output/"progress"/"identity.json").is_file() or (output/"evaluation_complete.json").exists():
        archive_partial(run,output,done)
    args=["--config",config,"--mode",mode,"--split",split,"--out",output]
    if ad: args+=["--adapter",ad]
    if smoke:args+=["--smoke"]
    execute("finance_llm.evaluate",*args)
    if not done(output):raise RuntimeError(f"Evaluation outputs incomplete or inconsistent: {output}")

def selection_record(run,cfg,smoke):
    values={r:read_completed_eval(run/"eval"/"validation"/f"{r}_rag",
            eval_expected(cfg,"rag","validation",smoke,adapter_for(run,cfg,f"{r}_rag")))["domain_score"] for r in TRAIN_ROUTES}
    best=max(TRAIN_ROUTES,key=lambda r:values[r])
    return {"best_route":best,"scoring_version":SCORER_VERSION,"selection_metric":"validation rag domain_score",
            "validation_scores":values,"tie_break_order":list(TRAIN_ROUTES)}

def select(run,cfg,smoke):
    record=selection_record(run,cfg,smoke)
    write_json(run/"selection.json",record)
    print("Selected on validation:",record["best_route"],record["validation_scores"])

def _sync_best_rag_validation(run,cfg,smoke):
    best=best_rag_source(read(run/"selection.json"))
    src=run/"eval"/"validation"/f"{best}_rag"
    dest=run/"eval"/"validation"/"best_rag"
    expected=eval_expected(cfg,"rag","validation",smoke,adapter_for(run,cfg,"best_rag"))
    done=lambda path:complete_eval(path,expected)
    if done(dest):
        print("Reuse completed evaluation",dest);return
    if not done(src):
        raise RuntimeError(f"Winning RAG validation incomplete or inconsistent: {src}")
    archive_partial(run,dest,done)
    dest.mkdir(parents=True,exist_ok=True)
    for name in (PREDICTIONS,FINANCE_REVIEW,UNANSWERABLE_REVIEW,METRICS,MARKER):
        shutil.copy2(src/name,dest/name)
    if not done(dest):
        raise RuntimeError(f"Evaluation outputs incomplete or inconsistent: {dest}")
    print("Synced validation best_rag from",src)

def check_selection(run,cfg,smoke):
    record=read(run/"selection.json")
    if record!=selection_record(run,cfg,smoke):
        raise ValueError("Selection does not match completed validation metrics. Run validation again.")
    return record

def report(run,cfg):
    smoke=read(run/"run_config.json")["smoke"]
    selection=check_selection(run,cfg,smoke)
    def metric_for(route):
        mode="rag" if route.endswith("_rag") else "closed"
        return read_completed_eval(run/"eval"/"test"/route,eval_expected(cfg,mode,"test",smoke,adapter_for(run,cfg,route)))
    base=metric_for("base")
    rows=[]
    for route in ALL_ROUTES:
        m=metric_for(route)
        source=best_rag_source(selection) if route=="best_rag" else route
        stages=plan(cfg).get(source,[])
        costs=[read(run/source/f"{i:02d}_{stage}"/"stage_metrics.json")
               for i,(stage,_) in enumerate(stages,1)]
        def human_average(filename,column):
            path=run/"eval"/"test"/route/filename
            if not path.exists():return None
            with path.open(encoding="utf-8-sig",newline="") as f:
                entries=list(csv.DictReader(f))
            if not entries or any(r.get(column,"").strip() not in ("0","1") for r in entries):return None
            return sum(int(r[column]) for r in entries)/len(entries)
        train_seconds=sum(x["train_seconds"] for x in costs)
        row={"route":route,"adapter_route":source,"scoring_version":SCORER_VERSION,"domain_score":m["domain_score"],
             "domain_exact_accuracy":m["domain_exact_accuracy"],"general_accuracy":m["general_accuracy"],
             "general_delta_vs_base":m["general_accuracy"]-base["general_accuracy"],
             "hallucination_rate":m["hallucination_rate"],"unsupported_number_rate":m["unsupported_final_number_rate"],
             "human_hallucination_rate":human_average("unanswerable_manual_review.csv","human_hallucination_0_or_1"),
             "strict_refusal_rate":m["strict_refusal_rate"],"semantic_refusal_rate":m["semantic_refusal_rate"],
             "hallucinated_numeric_rate":m["hallucinated_numeric_rate"],
             "gsm8k_relaxed_numeric":m["by_dataset"].get("GSM8K",{}).get("relaxed_numeric_accuracy"),
             "finqa_relaxed_numeric":m["by_dataset"].get("FinQA",{}).get("relaxed_numeric_accuracy"),
             "answerable_refusal_rate":m["answerable_refusal_rate"],
             "answerable_semantic_refusal_rate":m["answerable_semantic_refusal_rate"],
             "training_budget_hours":sum(minutes for _,minutes in stages)/60,"training_gpu_hours":train_seconds/3600,
             "training_wall_hours_including_setup":sum(c["total_wall_seconds"] for c in costs)/3600,
             "inference_gpu_hours":m["gpu_hours_inference"],"index_load_seconds":m["index_load_seconds"],
             "cpt_hours":sum(c["gpu_hours_train"] for c in costs if c["stage"]=="cpt"),
             "sft_hours":sum(c["gpu_hours_train"] for c in costs if c["stage"]=="sft"),
             "grpo_hours":sum(c["gpu_hours_train"] for c in costs if c["stage"]=="grpo"),
             "financebench_score":m["by_dataset"].get("FinanceBench",{}).get("score"),
             "financebench_human_accuracy":human_average("financebench_manual_review.csv","human_score_0_or_1"),
             "financebench_page_recall":m["by_dataset"].get("FinanceBench",{}).get("mean_gold_page_recall"),
             "gpu":m["gpu"],"smoke":m["smoke"]}
        rows.append(row)
    with (run/"stage_comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_json(run/"stage_comparison.json",rows)
    print(run/"stage_comparison.csv")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["train","validate","test","report","all","oracle"])
    p.add_argument("--config",default=str(ROOT/"configs"/"qwen3b.json"))
    p.add_argument("--run",default=str(ROOT/"runs"/"qwen3b"))
    p.add_argument("--route",choices=["all",*TRAIN_ROUTES],default="all")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    cfg=load_config(args.config); run=Path(args.run).resolve(); config=Path(args.config).resolve()
    ensure_run_config(run,cfg,args.smoke)
    if args.command in ("train","all"):
        train_routes(run,config,cfg,args.smoke,args.route)
    if args.command in ("validate","all"):
        for route in ("base","base_rag",*TRAIN_ROUTES,*(f"{r}_rag" for r in TRAIN_ROUTES)):
            evaluate_route(run,config,cfg,route,"validation",args.smoke)
        select(run,cfg,args.smoke)
        _sync_best_rag_validation(run,cfg,args.smoke)
    if args.command in ("test","all"):
        if (not (run/"selection.json").exists() or read(run/"selection.json").get("scoring_version")!=SCORER_VERSION):
            raise ValueError("Run validation and freeze selection with the current scorer before test.")
        check_selection(run,cfg,args.smoke)
        for route in ALL_ROUTES:
            evaluate_route(run,config,cfg,route,"test",args.smoke)
    if args.command in ("report","all"):report(run,cfg)
    if args.command=="oracle":
        for route in ("base",*TRAIN_ROUTES):evaluate_route(run,config,cfg,route,"test",args.smoke,oracle=True)
if __name__=="__main__":main()

