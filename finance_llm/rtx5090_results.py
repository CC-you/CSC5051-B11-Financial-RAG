"""Export actual full-run comparison charts, oracle results and validate completeness."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

from finance_llm.rtx5090_run import complete_train, complete_eval
from finance_llm.run import ALL_ROUTES, TRAIN_ROUTES, plan

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-dir",required=True)
    args=p.parse_args()
    run=Path(args.run_dir)
    with (run/"stage_comparison.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    assert {r["route"] for r in rows}==set(ALL_ROUTES) and len(rows)==len(ALL_ROUTES)
    cfg=json.loads((run/"run_config.json").read_text())
    assert not cfg["smoke"]
    for route,stages in plan(cfg["configuration"]).items():
        for i,(stage,_) in enumerate(stages,1):
            assert complete_train(run/route/f"{i:02d}_{stage}"),route
    for route in ALL_ROUTES:
        for split,n in (("validation",300),("test",1540)):
            d=run/"eval"/split/route
            assert complete_eval(d),(split,route)
            m=json.loads((d/"metrics.json").read_text())
            assert m["count"]==n and not m["smoke"],(split,route)
    oracle=[]
    for route in ("base",*TRAIN_ROUTES):
        path=run/"eval/oracle_test"/route/"metrics.json"
        if complete_eval(path.parent):
            m=json.loads(path.read_text())
            if m["count"]==1540 and not m["smoke"]:
                oracle.append({"route":route,"domain_score":m["domain_score"],
                               "domain_exact_accuracy":m["domain_exact_accuracy"],
                               "inference_gpu_hours":m["gpu_hours_inference"]})
    if oracle:
        with (run/"oracle_comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(oracle[0]))
            w.writeheader()
            w.writerows(oracle)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    x=np.arange(len(rows))
    labels=[r["route"].replace("_"," + ") for r in rows]
    fig,axes=plt.subplots(3,1,figsize=(13,11),layout="constrained")
    for ax in axes:
        ax.set_xticks(x,labels,rotation=25)
        ax.grid(axis="y",alpha=.25)
    for ax, keys, legend, title, ylabel in [
        (axes[0],("domain_score","general_accuracy"),("Financial score","General accuracy"),
         "Financial and general ability","Score (0–1)"),
        (axes[1],("hallucination_rate","answerable_refusal_rate"),("Unanswerable non-refusal","Answerable refusal"),
         "Refusal and automatic hallucination proxy","Rate (0–1)"),
        (axes[2],("training_gpu_hours","inference_gpu_hours"),("Training (inherited for RAG routes)","Inference"),
         "Measured GPU cost","GPU hours"),
    ]:
        ax.bar(x-.18,[float(r[keys[0]]) for r in rows],.36,label=legend[0])
        ax.bar(x+.18,[float(r[keys[1]]) for r in rows],.36,label=legend[1])
        ax.set_title(title);ax.set_ylabel(ylabel);ax.legend()
    axes[0].set_ylim(0,1);axes[1].set_ylim(0,1)
    fig.savefig(run/"stage_comparison.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
    print("Primary full-run result files passed checks:",run)
    print("Oracle completed routes:",len(oracle),"/",1+len(TRAIN_ROUTES))

if __name__=="__main__":main()

