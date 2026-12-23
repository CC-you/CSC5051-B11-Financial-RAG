"""Lazy GPU/model imports, reproducible 4-bit QLoRA, and input formatting."""
import json
from pathlib import Path
from .common import ROOT

def load_config(path):
    with Path(path).open() as f:
        return json.load(f)

def load_model(cfg, adapter=None, training=False, fresh=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA NVIDIA GPU required. Run training/evaluation on Linux or Colab/Kaggle, not the Mac CPU.")
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expose one CUDA GPU (CUDA_VISIBLE_DEVICES=0).")
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model_id=cfg["model_id"]
    revision=cfg["model_revision"]
    tokenizer=AutoTokenizer.from_pretrained(model_id,revision=revision,padding_side="left")
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    qcfg=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=revision,quantization_config=qcfg,
                torch_dtype=dtype,device_map={"":0},attn_implementation="sdpa")
    model.config.use_cache=not training
    if training:
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
    if adapter:
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=training)
    elif training and fresh:
        opt=cfg["lora"]
        model=get_peft_model(model,LoraConfig(task_type="CAUSAL_LM",r=opt["r"],lora_alpha=opt["alpha"],
                    lora_dropout=opt["dropout"],target_modules=opt["target_modules"],bias="none"))
    if training:
        model.print_trainable_parameters()
    else:
        model.eval()
    return model,tokenizer,dtype

def chat_tokens(tokenizer,messages,generate=False):
    return tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=generate)

def fit_context(row,context,tokenizer,limit,include_unit_hint=False):
    """Keep system/question intact, trimming only context on long evaluation examples."""
    from .common import finance_messages
    messages=finance_messages(row,context,include_unit_hint=include_unit_hint)
    if len(chat_tokens(tokenizer,messages,True))<=limit: return messages,False
    empty=finance_messages(row,"" if context is not None else None,include_unit_hint=include_unit_hint)
    overhead=len(chat_tokens(tokenizer,empty,True))
    if overhead>=limit: raise ValueError(f"Question alone exceeds prompt limit: {row['id']}")
    ids=tokenizer.encode(context or "",add_special_tokens=False)
    allowed=max(0,limit-overhead-16)
    while allowed>=0:
        # Keep both ends if source is long; never remove the question or answer header.
        head=(allowed+1)//2
        tail=allowed-head
        subset=ids[:head]+(ids[-tail:] if tail else [])
        txt=tokenizer.decode(subset,skip_special_tokens=True)
        messages=finance_messages(row,txt,include_unit_hint=include_unit_hint)
        if len(chat_tokens(tokenizer,messages,True))<=limit: return messages,True
        allowed-=32
    raise ValueError("Unable to fit input.")

