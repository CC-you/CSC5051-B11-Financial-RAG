import json
from pathlib import Path
import pytest

from finance_llm.rtx5090_run import complete_train, complete_eval, archive_partial, ensure_identity
from finance_llm.run import plan
from finance_llm.modeling import load_config
from finance_llm.common import ROOT
from finance_llm.answers import SCORER_VERSION
from finance_llm.evaluate import write_evaluation_outputs

def test_5090_config_preserves_training_design():
    cfg=load_config(ROOT/"configs/qwen7b_rtx5090.json")
    old=load_config(ROOT/"configs/qwen7b_a100.json")
    assert cfg["train"]==old["train"] and cfg["budget_minutes"]==old["budget_minutes"]
    assert cfg["model_revision"]==old["model_revision"] and cfg["eval"]["batch_size"]==2
    assert {sum(m for _,m in phases) for phases in plan(cfg).values()}=={90}

def test_incomplete_stage_preserved_and_completed_stage_reused(tmp_path):
    stage=tmp_path/"sft"/"01_sft"
    stage.mkdir(parents=True)
    (stage/"partial.txt").write_text("keep")
    archive_partial(tmp_path,stage,complete_train)
    assert not stage.exists()
    assert len(list((tmp_path/"_interrupted").rglob("partial.txt")))==1
    (stage/"adapter").mkdir(parents=True)
    (stage/"adapter"/"adapter_config.json").write_text("{}")
    (stage/"adapter"/"adapter_model.safetensors").write_bytes(b"x")
    (stage/"stage_metrics.json").write_text(json.dumps({"global_steps":2,"scoring_version":SCORER_VERSION}))
    assert complete_train(stage)
    archive_partial(tmp_path,stage,complete_train)
    assert stage.exists()

def test_eval_completion_needs_all_outputs(tmp_path):
    (tmp_path/"metrics.json").write_text(json.dumps({"count":1}))
    (tmp_path/"predictions.jsonl").write_text("{}\n")
    assert not complete_eval(tmp_path)
    for file in ("financebench_manual_review.csv","unanswerable_manual_review.csv"):
        (tmp_path/file).write_text("id,score\n")
    assert not complete_eval(tmp_path)
    write_evaluation_outputs(tmp_path,[{"id":"x","dataset":"FinQA","kind":"numeric"}],[],{"count":1})
    assert complete_eval(tmp_path)

def test_identity_mismatch(tmp_path):
    cfg=load_config(ROOT/"configs/qwen7b_rtx5090.json")
    ensure_identity(tmp_path,cfg,False,{"gpu":"5090"})
    ensure_identity(tmp_path,cfg,False,{"gpu":"5090"})
    with pytest.raises(RuntimeError):
        ensure_identity(tmp_path,cfg,False,{"gpu":"other"})

def test_rtx5090_results_six_routes(tmp_path,monkeypatch):
    import sys
    from finance_llm import rtx5090_results, run
    cfg=load_config(ROOT/"configs/qwen7b_rtx5090.json")
    run.ensure_run_config(tmp_path,cfg,False)
    for route,stages in plan(cfg).items():
        for i,(stage,minutes) in enumerate(stages,1):
            d=tmp_path/route/f"{i:02d}_{stage}"
            (d/"adapter").mkdir(parents=True)
            (d/"adapter/adapter_config.json").write_text("{}")
            (d/"adapter/adapter_model.safetensors").write_bytes(f"w-{route}-{stage}".encode())
            (d/"stage_metrics.json").write_text(json.dumps({
                "stage":stage,"global_steps":4,"scoring_version":SCORER_VERSION,
                "train_seconds":minutes*60,"total_wall_seconds":minutes*60+5,"gpu_hours_train":minutes/60,
            }))
    def make_eval(split,route,domain_score):
        mode="rag" if route.endswith("_rag") else "closed"
        ad=run.adapter_for(tmp_path,cfg,route)
        exp=run.eval_expected(cfg,mode,split,False,ad)
        out=tmp_path/"eval"/split/route
        out.mkdir(parents=True,exist_ok=True)
        rows=[{"id":f"r{i}","dataset":"FinQA","kind":"numeric"} for i in range(exp["count"])]
        metrics={**exp,"domain_score":domain_score,"domain_exact_accuracy":domain_score,
                 "general_accuracy":0.5,"hallucination_rate":0.1,"unsupported_final_number_rate":0.05,
                 "strict_refusal_rate":0.8,"semantic_refusal_rate":0.9,"hallucinated_numeric_rate":0.05,
                 "answerable_refusal_rate":0.0,"answerable_semantic_refusal_rate":0.0,
                 "gpu_hours_inference":0.1,"index_load_seconds":0.2,"gpu":"RTX 5090","by_dataset":{}}
        write_evaluation_outputs(out,rows,[],metrics)
    for r,sc in (("base",0.1),("base_rag",0.2),("sft",0.45),("cpt_sft",0.3),("sft_grpo",0.25),
                 ("sft_rag",0.4),("cpt_sft_rag",0.55),("sft_grpo_rag",0.5)):
        make_eval("validation",r,sc)
    run.select(tmp_path,cfg,False)
    sel=json.loads((tmp_path/"selection.json").read_text())
    assert sel["best_route"]=="cpt_sft" and sel["selection_metric"]=="validation rag domain_score"
    run._sync_best_rag_validation(tmp_path,cfg,False)
    for r in run.ALL_ROUTES:
        make_eval("test",r,0.5)
    run.report(tmp_path,cfg)
    monkeypatch.setattr(sys,"argv",["rtx5090_results","--run-dir",str(tmp_path)])
    rtx5090_results.main()
    assert (tmp_path/"stage_comparison.png").is_file()
