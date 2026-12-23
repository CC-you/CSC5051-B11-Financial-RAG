"""Summarize a real GPU smoke. Refusal probes are separate from formal test."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from .answers import SCORER_VERSION
from .artifacts import complete_eval, complete_train, read_completed_eval
from .common import write_json
from .run import ALL_ROUTES, plan


def review(run):
    run=Path(run)
    record=json.loads((run/"run_config.json").read_text())
    if not record["smoke"] or record["scoring_version"]!=SCORER_VERSION:
        raise ValueError("Expected a v3 smoke run")
    cfg=record["configuration"]
    stage_diagnostics={}
    technical_failures=[]
    for route,stages in plan(cfg).items():
        for i,(stage,_) in enumerate(stages,1):
            label=f"{route}/{i:02d}_{stage}"
            stage_dir=run/route/f"{i:02d}_{stage}"
            mpath=stage_dir/"stage_metrics.json"
            if not mpath.is_file():
                technical_failures.append(f"{label}: missing stage_metrics.json")
                continue
            m=json.loads(mpath.read_text())
            steps=int(m.get("global_steps") or 0)
            loss=m.get("training_loss")
            logged_losses=[r["loss"] for r in m.get("log_history",[]) if "loss" in r]
            loss_finite=isinstance(loss,(int,float)) and math.isfinite(loss) and all(
                isinstance(x,(int,float)) and math.isfinite(x) for x in logged_losses)
            train_s=float(m.get("train_seconds") or 0.0)
            sec_per_step=train_s/steps if steps>0 else None
            peak_alloc_gib=round(float(m.get("peak_allocated_bytes") or 0)/2**30,2)
            peak_res_gib=round(float(m.get("peak_reserved_bytes") or 0)/2**30,2)
            kl_ref=m.get("kl_reference")
            stage_diagnostics[label]={
                "stage":stage,"global_steps":steps,"training_loss":loss,"loss_finite":loss_finite,
                "train_seconds":round(train_s,2),
                "sec_per_step":round(sec_per_step,3) if sec_per_step is not None else None,
                "peak_allocated_gib":peak_alloc_gib,"peak_reserved_gib":peak_res_gib,
                "kl_reference":kl_ref,"complete":complete_train(stage_dir),
            }
            if not complete_train(stage_dir):
                technical_failures.append(f"{label}: incomplete training artifact")
            if steps<=0:
                technical_failures.append(f"{label}: global_steps == 0")
            if not loss_finite:
                technical_failures.append(f"{label}: non-finite loss ({loss})")
            if stage=="grpo" and not kl_ref:
                technical_failures.append(f"{label}: missing frozen SFT kl_reference (ref_model)")
    grpo_path=run/"sft_grpo/02_grpo/stage_metrics.json"
    logs=json.loads(grpo_path.read_text())["log_history"] if grpo_path.is_file() else []
    rows=[r for r in logs if "frac_reward_zero_std" in r and "grad_norm" in r]
    if not rows:
        raise ValueError("Missing GRPO diagnostics")
    fractions=[r["frac_reward_zero_std"] for r in rows]
    nonzero=sum(r["grad_norm"]>0 for r in rows)
    abstain=read_completed_eval(run/"eval/test/sft")["by_dataset"]["validation-controlled"]
    for route in ALL_ROUTES:
        if not complete_eval(run/"eval/test"/route):
            technical_failures.append(f"eval/test/{route}: incomplete")
    oracle=[]
    for model in ("base","cpt_sft","sft","sft_grpo"):
        d=run/"eval/oracle_test"/model
        if not complete_eval(d):
            technical_failures.append(f"eval/oracle_test/{model}: incomplete")
            oracle.append(0)
        else:
            oracle.append(read_completed_eval(d)["count"])
    mean_zero_std=mean(fractions)
    sft_sem_refusal=abstain["semantic_refusal_rate"]
    metric_warnings=[]
    if mean_zero_std>=.8025:
        metric_warnings.append(f"mean_zero_std_fraction={mean_zero_std:.4f} >= 0.8025")
    if nonzero<=0:
        metric_warnings.append("nonzero_gradient_intervals == 0")
    if sft_sem_refusal<=0:
        metric_warnings.append(f"sft_semantic_refusal_rate={sft_sem_refusal:.4f} <= 0")
    result={"grpo_logged_intervals":len(rows),"mean_zero_std_fraction":mean_zero_std,
            "nonzero_gradient_intervals":nonzero,"sft_semantic_refusal_rate":sft_sem_refusal,
            "sft_refusal_probes":abstain["count"],"oracle_row_counts":oracle,
            "stage_diagnostics":stage_diagnostics,
            "technical_checks_passed":not technical_failures,
            "technical_failures":technical_failures,
            "metric_warnings":metric_warnings,
            "observed_improvement_screen":mean_zero_std<.8025 and nonzero>0 and sft_sem_refusal>0,
            "interpretation":"Short-run directional diagnostics; not a significance test or a formal evaluation."}
    write_json(run/"smoke_review.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    print(json.dumps(review(p.parse_args().run),indent=2))
