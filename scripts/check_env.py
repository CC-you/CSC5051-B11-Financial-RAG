"""Run an actual CUDA/bitsandbytes kernel to catch incompatible environments."""
import importlib.metadata
import sys

def main():
    import torch
    import bitsandbytes as bnb
    from transformers import AutoTokenizer
    from trl import GRPOConfig
    print("Python:",sys.version.split()[0])
    for name in ("torch","transformers","trl","peft","bitsandbytes","accelerate","datasets","huggingface-hub","tokenizers"):
        print(name,importlib.metadata.version(name))
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable. Select an NVIDIA GPU runtime.")
    if torch.cuda.device_count()!=1:
        raise SystemExit("Expose exactly one GPU using CUDA_VISIBLE_DEVICES=0")
    print("GPU:",torch.cuda.get_device_name(0),"VRAM GiB:",round(torch.cuda.get_device_properties(0).total_memory/2**30,2),
          "CUDA:",torch.version.cuda,"BF16:",torch.cuda.is_bf16_supported())
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    layer=bnb.nn.Linear4bit(64,32,compute_dtype=dtype,quant_type="nf4",compress_statistics=True).to("cuda")
    result=layer(torch.randn(2,64,device="cuda",dtype=dtype))
    assert result.shape==(2,32) and torch.isfinite(result).all()
    c=GRPOConfig(output_dir="/tmp/fin_grpo_check",per_device_train_batch_size=1,
                 gradient_accumulation_steps=8,num_generations=8,generation_batch_size=8,
                 beta=0.04,report_to="none",bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16)
    assert c.gradient_accumulation_steps==8 and c.num_generations==8 and c.generation_batch_size==8
    print("CUDA NF4 forward pass and GRPOConfig (8/8/8, beta=0.04) passed.")

if __name__=="__main__":main()

