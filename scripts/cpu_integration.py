import copy
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer,models,pre_tokenizers
from transformers import PreTrainedTokenizerFast,Qwen2Config,Qwen2ForCausalLM,TrainingArguments,Trainer,set_seed
from trl import GRPOConfig,GRPOTrainer
from finance_llm.train import sft_records,collator,grpo_records
from finance_llm.metrics import grpo_reward
from finance_llm.evaluate import evaluate
from finance_llm.common import DATA, write_json

torch.set_num_threads(1)
set_seed(42)
words=["<pad>","<eos>","<unk>","system","user","assistant","Final","answer",":","4","5","Revenue","?","Financial","report","."]
tok=Tokenizer(models.WordLevel({s:i for i,s in enumerate(words)},unk_token="<unk>"))
tok.pre_tokenizer=pre_tokenizers.Whitespace()
t=PreTrainedTokenizerFast(tokenizer_object=tok,bos_token=None,eos_token="<eos>",pad_token="<pad>",unk_token="<unk>")
t.chat_template="{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' <eos> ' }}{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
q=Qwen2Config(vocab_size=len(t),hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,eos_token_id=1,pad_token_id=0)
model=get_peft_model(Qwen2ForCausalLM(q),LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
rows=[dict(id=str(i),dataset="FinQA",document_id="d",question="Revenue?",context="Financial report.",answer="4",unit="",ground_truth='"4"') for i in range(8)]
with tempfile.TemporaryDirectory() as out:
    common=dict(output_dir=out,use_cpu=True,bf16=False,fp16=False,max_steps=1,report_to="none",save_strategy="no",logging_steps=1,disable_tqdm=True,per_device_train_batch_size=1,remove_unused_columns=False)
    records,_=sft_records(rows,t,256,8)
    tr=Trainer(model=model,args=TrainingArguments(**common),train_dataset=Dataset.from_list(records),data_collator=lambda f:collator(f,t.pad_token_id))
    sft=tr.train()
    ref=copy.deepcopy(model).requires_grad_(False).eval()
    rec,_=grpo_records(rows,t,256,8)
    t.padding_side="left"
    gr=GRPOTrainer(model=model,processing_class=t,args=GRPOConfig(**common,gradient_accumulation_steps=8,num_generations=8,generation_batch_size=8,max_prompt_length=256,max_completion_length=4,beta=.04,use_vllm=False,gradient_checkpointing=False),train_dataset=Dataset.from_list(rec),reward_funcs=grpo_reward)
    gr.ref_model=gr.accelerator.prepare_model(ref,evaluation_mode=True)
    online=gr.train()
    pred=evaluate(model.eval(),t,{"eval":{"batch_size":2,"max_prompt_tokens":256,"max_new_tokens":4}},rows[:3],"oracle")
    assert sft.global_step==online.global_step==1 and len(pred)==3
    write_json(DATA/"cpu_integration.json",dict(device="CPU",fixture="random one-layer Qwen2, 32 hidden units, toy vocabulary, unquantized",sft_optimizer_steps=sft.global_step,grpo_optimizer_steps=online.global_step,generations_per_group=8,beta=.04,oracle_rows=len(pred),toy_grpo_reward=gr.state.log_history[0]["reward"],toy_gradient_norm=gr.state.log_history[0]["grad_norm"],scope="Trainer, reference and generation API integration only. No model quality estimate."))
