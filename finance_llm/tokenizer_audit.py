"""Check both pinned Qwen tokenizers without downloading any model weights."""
import random
from .common import DATA, ROOT, read_jsonl, write_json
from .modeling import load_config
from .train import mixed_sft_records,mixed_grpo_records,pack_cpt

def main():
    from transformers import AutoTokenizer
    results={}
    for profile in ("qwen7b_a100",):
        cfg=load_config(ROOT/"configs"/(profile+".json"))
        t=AutoTokenizer.from_pretrained(cfg["model_id"],revision=cfg["model_revision"])
        opt=cfg["train"]
        rows=read_jsonl(DATA/"sft.jsonl")
        random.Random(cfg["seed"]).shuffle(rows)
        sft,d,quotas=mixed_sft_records(rows,t,opt["max_length"],opt["sft_samples"],cfg["seed"])
        assert len(sft)==opt["sft_samples"]
        info={"sft_recipe_counts":quotas,"sft_selected":len(sft),"sft_skipped_before_selection":d}
        rows=read_jsonl(DATA/"grpo.jsonl")
        random.Random(cfg["seed"]).shuffle(rows)
        grpo,d,grpo_counts=mixed_grpo_records(rows,t,opt["grpo_prompt_length"],opt["grpo_samples"],cfg["seed"])
        assert len(grpo)==opt["grpo_samples"]
        info.update(grpo_selected=len(grpo),grpo_skipped_before_selection=d,grpo_answerable_counts=grpo_counts)
        blocks=list(pack_cpt(read_jsonl(DATA/"cpt.jsonl"),t,opt["cpt_block_size"]))
        info.update(cpt_packed_tokens=sum(len(b["input_ids"]) for b in blocks),cpt_blocks=len(blocks))
        results[profile]=info
    write_json(DATA/"tokenizer_audit.json",results)
    print(results)

if __name__=="__main__":main()

