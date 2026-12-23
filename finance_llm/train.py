"""CPT, response-masked SFT and verifier GRPO under measured wall-clock GPU budgets."""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

from .common import DATA, training_messages, sample, read_jsonl, sha256, write_json
from .metrics import grpo_reward, discrete_question
from collections import defaultdict
from .answers import SCORER_VERSION
from .modeling import chat_tokens, load_config, load_model

def pack_cpt(rows,tokenizer,block_size):
    buffer=[]
    for r in rows:
        buffer.extend(tokenizer.encode(r["text"],add_special_tokens=False)+[tokenizer.eos_token_id])
        while len(buffer)>=block_size:
            ids=buffer[:block_size]
            buffer=buffer[block_size:]
            yield {"input_ids":ids,"labels":ids.copy(),"attention_mask":[1]*len(ids)}
    if len(buffer)>=32:
        yield {"input_ids":buffer,"labels":buffer.copy(),"attention_mask":[1]*len(buffer)}

def sft_records(rows,tokenizer,max_length,n,include_unit_hint=False):
    output=[]
    dropped=0
    for r in rows:
        prompt=training_messages(r,include_unit_hint=include_unit_hint)
        full=training_messages(r,True,include_unit_hint)
        prefix=chat_tokens(tokenizer,prompt,True)
        ids=chat_tokens(tokenizer,full,False)
        if len(ids)>max_length or ids[:len(prefix)]!=prefix or len(ids)<=len(prefix):
            dropped+=1
            continue
        output.append({"input_ids":ids,"attention_mask":[1]*len(ids),
                       "labels":[-100]*len(prefix)+ids[len(prefix):]})
        if len(output)==n: break
    return output,dropped

def grpo_records(rows,tokenizer,max_length,n,include_unit_hint=False,count_ids=()):
    output=[]; dropped=0
    for r in rows:
        prompt=training_messages(r,include_unit_hint=include_unit_hint)
        if len(chat_tokens(tokenizer,prompt,True))>max_length:
            dropped+=1
            continue
        ans_flag = r.get("answerable", True) is not False
        output.append({
            "prompt": prompt,
            "ground_truth": r["ground_truth"],
            "unit": r.get("unit", ""),
            "discrete": ans_flag and (r["id"] in count_ids or discrete_question(r["question"])),
            "answerable": ans_flag,
            "question": r.get("question", ""),
            "document_id": r.get("document_id", ""),
        })
        if len(output)==n: break
    return output,dropped


def mixed_grpo_records(rows, tokenizer, limit, n, seed, include_unit_hint=False, count_ids=(), min_unanswerable=None):
    answerable = [r for r in rows if r.get("answerable", True) is not False]
    unanswerable = [r for r in rows if r.get("answerable", True) is False]
    if not answerable or not unanswerable:
        records, dropped = grpo_records(rows, tokenizer, limit, n, include_unit_hint, count_ids)
        if len(records) != n:
            raise ValueError(f"Insufficient eligible GRPO samples: {len(records)}/{n}")
        quotas = {
            "answerable": sum(1 for r in records if r["answerable"]),
            "unanswerable": sum(1 for r in records if not r["answerable"]),
        }
        return records, dropped, quotas
    unans_quota = round(n * len(unanswerable) / len(rows))
    if min_unanswerable is None:
        min_unanswerable = 2 if n >= 4 else (1 if n >= 2 else 0)
    unans_quota = max(min_unanswerable, unans_quota)
    unans_quota = min(unans_quota, len(unanswerable), n - 1 if n >= 2 else n)
    ans_quota = n - unans_quota
    ans_part, ans_dropped = grpo_records(answerable, tokenizer, limit, ans_quota, include_unit_hint, count_ids)
    if len(ans_part) != ans_quota:
        raise ValueError(f"Insufficient eligible answerable GRPO samples: {len(ans_part)}/{ans_quota}")
    by_construction = defaultdict(list)
    for r in unanswerable:
        by_construction[r.get("construction", "refusal")].append(r)
    if len(by_construction) > 1 and unans_quota >= len(by_construction):
        c_keys = sorted(by_construction)
        c_quotas = {k: len(by_construction[k]) * unans_quota // len(unanswerable) for k in c_keys}
        rem = sorted(c_keys, key=lambda k: (-(len(by_construction[k]) * unans_quota % len(unanswerable)), k))
        for k in rem[:unans_quota - sum(c_quotas.values())]:
            c_quotas[k] += 1
        unans_part, unans_dropped = [], 0
        for k in c_keys:
            amt = c_quotas[k]
            if not amt:
                continue
            part, skipped = grpo_records(by_construction[k], tokenizer, limit, amt, include_unit_hint, count_ids)
            if len(part) != amt:
                raise ValueError(f"Insufficient eligible {k} GRPO refusal samples: {len(part)}/{amt}")
            unans_part.extend(part)
            unans_dropped += skipped
    else:
        unans_part, unans_dropped = grpo_records(unanswerable, tokenizer, limit, unans_quota, include_unit_hint, count_ids)
        if len(unans_part) != unans_quota:
            raise ValueError(f"Insufficient eligible unanswerable GRPO samples: {len(unans_part)}/{unans_quota}")
    records = ans_part + unans_part
    random.Random(seed).shuffle(records)
    return records, ans_dropped + unans_dropped, {"answerable": ans_quota, "unanswerable": unans_quota}

def mixed_sft_records(rows, tokenizer, limit, n, seed, include_unit_hint=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row["recipe"]].append(row)
    quotas = {k:len(v)*n//len(rows) for k,v in groups.items()}
    remainders = sorted(groups, key=lambda k: (-(len(groups[k])*n % len(rows)), k))
    for key in remainders[:n-sum(quotas.values())]:
        quotas[key] += 1
    records, dropped = [], 0
    for key, amount in quotas.items():
        if not amount:
            continue
        part, skipped = sft_records(groups[key],tokenizer,limit,amount,include_unit_hint)
        if len(part) != amount:
            raise ValueError(f"Insufficient eligible {key} samples: {len(part)}/{amount}")
        records.extend(part)
        dropped += skipped
    random.Random(seed).shuffle(records)
    return records, dropped, quotas


def cosine_budget(progress, warmup):
    progress = min(1., max(0., progress))
    if progress < warmup:
        return progress / warmup
    return (1. + math.cos(math.pi * (progress-warmup)/(1.-warmup))) / 2.


def collator(features,pad_token_id):
    import torch
    width=max(len(f["input_ids"]) for f in features)
    batch={}
    for key,pad in [("input_ids",pad_token_id),("attention_mask",0),("labels",-100)]:
        batch[key]=torch.tensor([f[key]+[pad]*(width-len(f[key])) for f in features],dtype=torch.long)
    return batch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--stage",required=True,choices=["cpt","sft","grpo"])
    p.add_argument("--out",required=True)
    p.add_argument("--adapter")
    p.add_argument("--minutes",required=True,type=float)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from importlib.metadata import version
    cfg=load_config(args.config); opt=cfg["train"]
    if args.minutes<=0: raise ValueError("Budget must be positive")
    out=Path(args.out).resolve()
    if out.exists(): raise SystemExit(f"Output already exists: {out}. Select a new run directory.")
    out.mkdir(parents=True)
    set_seed(cfg["seed"])
    # Download/cache model before timing. GPU wall clock includes actual training and synchronization;
    # model preparation and export are separately recorded.
    started=time.perf_counter()
    model,tokenizer,dtype=load_model(cfg,args.adapter,training=True,fresh=not args.adapter)
    model_ready=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    source=DATA/(args.stage+".jsonl")
    rows=read_jsonl(source)
    random.Random(cfg["seed"]).shuffle(rows)
    recipe_counts = {}
    grpo_counts = {}
    unit_hint = cfg["eval"]["include_unit_hint"]
    if args.stage=="cpt":
        if args.smoke: rows=rows[:8]
        records=list(pack_cpt(rows,tokenizer,opt["cpt_block_size"]))
        dropped=0
    elif args.stage=="sft":
        expected=64 if args.smoke else opt["sft_samples"]
        records,dropped,recipe_counts=mixed_sft_records(rows,tokenizer,opt["max_length"],expected,cfg["seed"],unit_hint)
        if len(records)!=expected: raise ValueError(f"SFT sample target not met: {len(records)}/{expected}")
    else:
        expected=8 if args.smoke else opt["grpo_samples"]
        count_ids={r["id"] for r in read_jsonl(DATA/"discrete_counts.jsonl")}
        records,dropped,grpo_counts=mixed_grpo_records(rows,tokenizer,opt["grpo_prompt_length"],expected,cfg["seed"],unit_hint,count_ids)
        if len(records)!=expected: raise ValueError(f"GRPO sample target not met: {len(records)}/{expected}")
    if len(records)<(4 if args.stage=="grpo" else 1):
        raise ValueError(f"Too few eligible records after token-length filter: {len(records)}")
    print(f"{args.stage}: {len(records)} examples/blocks, {dropped} skipped for length/template",flush=True)
    dataset=Dataset.from_list(records)
    max_steps=(8 if args.stage in {"sft","grpo"} else 2) if args.smoke else opt["max_steps"]
    val_source=read_jsonl(DATA/"finance_validation.jsonl")
    validation,_=sft_records(sample(val_source,len(val_source),cfg["seed"]),tokenizer,opt["max_length"],
                             2 if args.smoke else opt["validation_examples"],unit_hint)
    validation_interval=2 if args.smoke else opt["validation_steps"]
    validation_history=[]
    class Budget(TrainerCallback):
        begin=None
        elapsed=0
        time_stop=False
        def on_train_begin(self,args,state,control,**kwargs):
            torch.cuda.synchronize()
            self.begin=time.perf_counter()
        def on_step_end(self,args,state,control,**kwargs):
            torch.cuda.synchronize()
            if state.global_step % validation_interval == 0:
                model = kwargs["model"]
                model.eval()
                summed, tokens = 0., 0
                try:
                    with torch.no_grad():
                        for record in validation:
                            batch = {k:v.to(model.device) for k,v in collator([record],tokenizer.pad_token_id).items()}
                            count = int(batch["labels"][:,1:].ne(-100).sum())
                            summed += float(model(**batch,use_cache=False).loss)*count
                            tokens += count
                finally:
                    model.train()
                entry = {"step":state.global_step,"finance_validation_nll":summed/tokens}
                validation_history.append(entry)
                print(entry,flush=True)
            self.elapsed=time.perf_counter()-self.begin
            if self.elapsed>=budget_seconds:
                self.time_stop=True
                control.should_training_stop=True
            return control
        def on_train_end(self,args,state,control,**kwargs):
            torch.cuda.synchronize()
            self.elapsed=time.perf_counter()-self.begin
    budget_seconds=args.minutes*60
    timer=Budget()
    common=dict(output_dir=str(out/"trainer"),max_steps=max_steps,
        per_device_train_batch_size=opt["batch_size"],
        gradient_accumulation_steps=opt["grad_accum"] if args.stage!="grpo" else opt["grpo_grad_accum"],
        learning_rate=opt["learning_rates"][args.stage],
        lr_scheduler_type="cosine" if args.stage=="sft" else "constant",
        warmup_ratio=opt["warmup_ratio"] if args.stage=="sft" else 0.,
        optim="adamw_torch",max_grad_norm=1.0,
        logging_steps=1 if args.smoke else 10,save_strategy="no",eval_strategy="no",
        report_to="none",seed=cfg["seed"],data_seed=cfg["seed"],dataloader_num_workers=0,
        bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False})
    if args.stage=="grpo":
        tokenizer.padding_side="left"
        if not args.adapter:
            raise ValueError("GRPO needs a completed SFT adapter for its KL reference")
        training_args=GRPOConfig(**common,max_prompt_length=opt["grpo_prompt_length"],
            max_completion_length=opt["grpo_completion_length"],num_generations=opt["grpo_generations"],
            generation_batch_size=opt["grpo_generations"],num_iterations=1,
            temperature=0.9,top_p=0.95,beta=opt["grpo_beta"],loss_type="grpo",scale_rewards=True,
            use_vllm=False,remove_unused_columns=False,disable_dropout=True)
        trainer=GRPOTrainer(model=model,processing_class=tokenizer,
                args=training_args,train_dataset=dataset,reward_funcs=grpo_reward,callbacks=[timer])
        # TRL 0.18.2 otherwise disables the LoRA adapter when evaluating KL,
        # which would anchor to the bare base instead of the incoming SFT.
        reference,_,_=load_model(cfg,args.adapter)
        reference.requires_grad_(False)
        trainer.ref_model=trainer.accelerator.prepare_model(reference,evaluation_mode=True)
    else:
        training_args=TrainingArguments(**common,remove_unused_columns=False)
        trainer=Trainer(model=model,args=training_args,train_dataset=dataset,
                        data_collator=lambda fs:collator(fs,tokenizer.pad_token_id),callbacks=[timer])
    if args.stage=="sft":
        if opt["sft_lr_scheduler"] != "budget_cosine":
            raise ValueError("Expected a budget_cosine SFT scheduler")
        # The sentinel max_steps is not the training horizon: for a timed
        # experiment schedule progress against the measured stage wall clock.
        optimizer = trainer.create_optimizer()
        def lr_factor(step):
            if args.smoke:
                progress=(step+1)/max_steps
            else:
                elapsed=time.perf_counter()-timer.begin if timer.begin is not None else 0.
                progress=max(1./budget_seconds,elapsed/budget_seconds)
            return cosine_budget(progress,opt["warmup_ratio"])
        trainer.lr_scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
    result=trainer.train()
    if not math.isfinite(result.training_loss):
        raise RuntimeError(f"Non-finite loss: {result.training_loss}")
    if trainer.state.global_step<1: raise RuntimeError("No optimizer steps completed")
    adapter=out/"adapter"
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(adapter)
    torch.cuda.synchronize()
    total=time.perf_counter()-started
    metrics={"stage":args.stage,"scoring_version":SCORER_VERSION,"parent_adapter":str(Path(args.adapter).resolve()) if args.adapter else None,
      "model_id":cfg["model_id"],"revision":cfg["model_revision"],"smoke":args.smoke,
      "requested_seconds":budget_seconds,"train_seconds":timer.elapsed,"gpu_hours_train":timer.elapsed/3600,
      "total_wall_seconds":total,"model_load_seconds":model_ready-started,
      "global_steps":trainer.state.global_step,"stop_reason":"time_budget" if timer.time_stop else "step_cap",
      "actual_records":len(records),"sft_recipe_counts":recipe_counts,"grpo_answerable_counts":grpo_counts,"validation_history":validation_history,
      "lr_schedule":"budget_cosine" if args.stage=="sft" else "constant",
      "kl_reference":str(args.adapter) if args.stage=="grpo" else None,"filtered_rows":dropped,"training_loss":result.training_loss,
      "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
      "gpu":torch.cuda.get_device_name(0),"input_sha256":sha256(source),
      "versions":{k:version(k) for k in ("torch","transformers","trl","peft","bitsandbytes","datasets")},
      "log_history":trainer.state.log_history}
    write_json(out/"config.json",cfg)
    write_json(out/"stage_metrics.json",metrics)
    print(json.dumps({k:v for k,v in metrics.items() if k!="log_history"},indent=2),flush=True)
if __name__=="__main__": main()

