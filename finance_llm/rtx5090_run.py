"""RTX 5090 run manager with consistent hardware and safe stage-level restart."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .common import DATA, ROOT, sha256, write_json
from .modeling import load_config
from .run import ALL_ROUTES, TRAIN_ROUTES, plan
from .artifacts import complete_train, complete_eval, archive_partial, run_config_record

ORACLE_ROUTES = ("base", *TRAIN_ROUTES)
VERSIONS = ("torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate", "datasets")

def load_json(path):
    return json.loads(Path(path).read_text())

def source_hashes():
    files = (sorted((ROOT/"finance_llm").glob("*.py")) +
             [ROOT/"requirements-rtx5090.txt", ROOT/"scripts/setup_rtx5090.sh", ROOT/"scripts/check_rtx5090.py"])
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}

def gpu_identity():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Expose exactly one CUDA GPU. Run scripts/check_rtx5090.py first.")
    props=torch.cuda.get_device_properties(0)
    if "5090" not in props.name or props.total_memory/2**30 < 29 or torch.cuda.get_device_capability(0)!=(12,0):
        raise RuntimeError(f"Expected RTX 5090 32GB, found {props.name}: {props.total_memory/2**30:.2f} GiB")
    versions={k:importlib.metadata.version(k) for k in VERSIONS}
    if torch.version.cuda!="12.8" or versions["torch"].split("+")[0]!="2.7.1" or versions["bitsandbytes"]!="0.47.0":
        raise RuntimeError("Incorrect 5090 environment. Run scripts/setup_rtx5090.sh or scripts/check_rtx5090.py.")
    return {"gpu":props.name,"memory_class_gb":32,"capability":[12,0],"cuda":torch.version.cuda,
            "versions":versions,"bf16":torch.cuda.is_bf16_supported()}

def ensure_identity(run_dir, cfg, smoke, identity):
    run_dir.mkdir(parents=True, exist_ok=True)
    path=run_dir/"rtx5090_identity.json"
    manifest=sha256(DATA/"manifest.json")
    expected={"hardware":identity,"configuration":cfg,"smoke":bool(smoke),
              "data_manifest_sha256":manifest,"source_hashes":source_hashes()}
    if path.exists() and load_json(path)!=expected:
        raise RuntimeError("Existing run uses different hardware, code, dependency, configuration or data. Choose a new --run-dir.")
    runconf=run_dir/"run_config.json"
    if runconf.exists() and not path.exists():
        raise RuntimeError("Run exists without an RTX 5090 identity record. Choose a new --run-dir.")
    if runconf.exists() and load_json(runconf)!=run_config_record(cfg,smoke):
        raise RuntimeError("Existing run configuration differs. Choose a new --run-dir.")
    if not path.exists(): write_json(path,expected)


def event(run_dir, obj):
    with (run_dir/"attempts.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(obj,ensure_ascii=False)+"\n")

def phase(command, run_dir, config, cfg, identity, smoke=False, route=None):
    ensure_identity(run_dir,cfg,smoke,identity)
    if command in {"train","all"}:
        for name in (TRAIN_ROUTES if route is None else (route,)):
            for i,(stage,_) in enumerate(plan(cfg)[name],1):
                archive_partial(run_dir,run_dir/name/f"{i:02d}_{stage}",complete_train)
    args=[sys.executable,"-m","finance_llm.run",command,"--config",str(config),"--run",str(run_dir)]
    if route: args.extend(["--route",route])
    if smoke: args.append("--smoke")
    ident=uuid.uuid4().hex
    now=lambda:dt.datetime.now(dt.timezone.utc).isoformat()
    start=time.perf_counter()
    event(run_dir,{"attempt":ident,"event":"start","utc":now(),"command":args})
    try:
        subprocess.run(args,cwd=ROOT,check=True)
    except BaseException as exc:
        event(run_dir,{"attempt":ident,"event":"failed","utc":now(),"wall_seconds":time.perf_counter()-start,
                       "error":str(exc)})
        raise
    else:
        event(run_dir,{"attempt":ident,"event":"completed","utc":now(),"wall_seconds":time.perf_counter()-start})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("smoke","train","validate","test","report","oracle","all"))
    p.add_argument("--config",default=str(ROOT/"configs/qwen7b_rtx5090.json"))
    p.add_argument("--run-dir",default=str(ROOT/"runs/rtx5090_qwen7b_v3"))
    p.add_argument("--route",choices=TRAIN_ROUTES)
    p.add_argument("--skip-smoke",action="store_true",help="For all only; use after successful smoke.")
    p.add_argument("--skip-oracle",action="store_true",help="For all only; omit extra same-evidence diagnosis.")
    args=p.parse_args()
    if args.route and args.command!="train": p.error("--route is only for train.")
    cfg_path=Path(args.config).resolve()
    cfg=load_config(cfg_path)
    run_dir=Path(args.run_dir).resolve()
    smoke_dir=run_dir.with_name(run_dir.name+"_smoke")
    identity=gpu_identity()
    if args.command in ("smoke","all") and not (args.command=="all" and args.skip_smoke):
        phase("all",smoke_dir,cfg_path,cfg,identity,smoke=True)
        if args.command=="smoke": return
    if args.command=="all":
        for command in ("train","validate","test","report"):
            phase(command,run_dir,cfg_path,cfg,identity)
        if not args.skip_oracle: phase("oracle",run_dir,cfg_path,cfg,identity)
        subprocess.run([sys.executable,"-m","finance_llm.rtx5090_results","--run-dir",str(run_dir)],cwd=ROOT,check=True)
    else:
        phase(args.command,run_dir,cfg_path,cfg,identity,route=args.route)

if __name__=="__main__":main()

