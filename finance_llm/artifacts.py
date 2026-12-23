"""One completion protocol for CLI, notebooks and resumed experiments."""
from __future__ import annotations

import csv
import datetime as dt
import json
import shutil
import uuid
from pathlib import Path

from .answers import SCORER_VERSION
from .common import DATA, ROOT, sha256, write_json, iter_jsonl

MARKER="evaluation_complete.json"
PREDICTIONS="predictions.jsonl"
METRICS="metrics.json"
FINANCE_REVIEW="financebench_manual_review.csv"
UNANSWERABLE_REVIEW="unanswerable_manual_review.csv"

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def implementation_hashes():
    modules=("answers","artifacts","common","eval_progress","evaluate","metrics","modeling","retrieval","run","train")
    return {name:sha256(ROOT/"finance_llm"/(name+".py")) for name in modules}

def run_config_record(cfg,smoke):
    return {"configuration":cfg,"smoke":bool(smoke),"data_manifest_sha256":sha256(DATA/"manifest.json"),
            "scoring_version":SCORER_VERSION,"implementation":implementation_hashes()}

def adapter_signature(adapter):
    """Content identity survives moving a completed run to another machine."""
    if adapter is None:return None
    folder=Path(adapter)
    weights=[folder/name for name in ("adapter_model.safetensors","adapter_model.bin") if (folder/name).is_file()]
    if not weights:raise FileNotFoundError(f"No adapter weights in {folder}")
    return {p.name:sha256(p) for p in [folder/"adapter_config.json",*weights]}

def complete_train(path):
    try:
        path=Path(path)
        metrics=read_json(path/"stage_metrics.json")
        adapter=path/"adapter"
        return (metrics["global_steps"]>0 and metrics.get("scoring_version")==SCORER_VERSION
                and (adapter/"adapter_config.json").is_file()
                and any(f.is_file() and f.stat().st_size>0 for f in
                        (adapter/"adapter_model.safetensors",adapter/"adapter_model.bin")))
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return False

def _review_ids(path,required):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if not set(required)<=set(reader.fieldnames or []):raise ValueError("Missing review columns")
        ids=[row["id"] for row in reader]
    if len(ids)!=len(set(ids)) or any(not x for x in ids):raise ValueError("Duplicate/empty review IDs")
    return set(ids)

def _inspect_eval(folder):
    folder=Path(folder)
    m=read_json(folder/METRICS)
    if m.get("scoring_version")!=SCORER_VERSION:raise ValueError("Wrong scorer version")
    rows=list(iter_jsonl(folder/PREDICTIONS))
    if not isinstance(m.get("count"),int) or m["count"]<=0 or m["count"]!=len(rows):
        raise ValueError("Prediction count mismatch")
    ids=[x["id"] for x in rows]
    if len(ids)!=len(set(ids)) or any(not x for x in ids):raise ValueError("Duplicate/empty prediction IDs")
    financebench={r["id"] for r in rows if r["dataset"]=="FinanceBench"}
    unanswerable={r["id"] for r in rows if r["kind"]=="unanswerable"}
    if _review_ids(folder/FINANCE_REVIEW,("id","question","gold","response","automatic_score","human_score_0_or_1","notes"))!=financebench:
        raise ValueError("FinanceBench review rows mismatch")
    if _review_ids(folder/UNANSWERABLE_REVIEW,("id","question","response","excerpt","automatic_nonrefusal","human_hallucination_0_or_1","notes"))!=unanswerable:
        raise ValueError("Unanswerable review rows mismatch")
    return m, {"scoring_version":SCORER_VERSION,"count":len(rows),
               "prediction_sha256":sha256(folder/PREDICTIONS),"metrics_sha256":sha256(folder/METRICS),
               "financebench_review_count":len(financebench),"unanswerable_review_count":len(unanswerable)}

def mark_evaluation_complete(folder):
    """Called only after all four products are written, with atomic marker creation."""
    _,manifest=_inspect_eval(folder)
    write_json(Path(folder)/MARKER,manifest)

def read_completed_eval(folder,expected=None):
    folder=Path(folder)
    marker=read_json(folder/MARKER)
    metrics,observed=_inspect_eval(folder)
    if marker!=observed:raise ValueError(f"Evaluation completion marker does not match {folder}")
    if expected and any(metrics.get(k)!=v for k,v in expected.items()):
        raise ValueError(f"Evaluation metadata does not match requested run: {folder}")
    return metrics

def complete_eval(folder,expected=None):
    try:
        read_completed_eval(folder,expected)
        return True
    except (OSError,ValueError,KeyError,TypeError,AttributeError,csv.Error):
        return False

def archive_partial(run_dir,folder,completed):
    run_dir,folder=Path(run_dir),Path(folder)
    if folder.exists() and not completed(folder):
        stamp=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
        rel=str(folder.relative_to(run_dir)).replace("/","__")
        dest=run_dir/"_interrupted"/f"{stamp}_{uuid.uuid4().hex[:6]}_{rel}"
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(folder),str(dest))
        print("Archived incomplete stage:",dest,flush=True)

