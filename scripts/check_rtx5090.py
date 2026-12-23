"""Fail early unless Blackwell CUDA and actual 4-bit forward/backward are working."""
import importlib.metadata
import json
import sys

def main():
    import torch
    import bitsandbytes as bnb
    from trl import GRPOConfig
    versions={name:importlib.metadata.version(name) for name in ("torch","transformers","trl","peft","bitsandbytes",
                       "accelerate","datasets","huggingface-hub","tokenizers","numpy","pyarrow","pandas")}
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; rent an RTX 5090 and use a driver supporting CUDA 12.8.")
    if torch.cuda.device_count()!=1:
        raise SystemExit("Expose exactly one GPU using CUDA_VISIBLE_DEVICES.")
    prop=torch.cuda.get_device_properties(0)
    capability=torch.cuda.get_device_capability(0)
    info={"gpu":prop.name,"vram_gib":round(prop.total_memory/2**30,2),
          "capability":list(capability),"cuda":torch.version.cuda,"arch_list":torch.cuda.get_arch_list(),
          "bf16":torch.cuda.is_bf16_supported(),"versions":versions,"python":sys.version.split()[0]}
    print(json.dumps(info,indent=2),flush=True)
    if "5090" not in prop.name or prop.total_memory/2**30 < 29:
        raise SystemExit("Expected a full RTX 5090/5090D-class 32 GB GPU.")
    if capability!=(12,0) or "sm_120" not in torch.cuda.get_arch_list():
        raise SystemExit("Torch must include Blackwell sm_120 kernels; install the CUDA 12.8 wheel.")
    if torch.version.cuda!="12.8" or versions["torch"].split("+")[0]!="2.7.1":
        raise SystemExit("Expected torch 2.7.1 CUDA 12.8; rerun setup_rtx5090.sh.")
    if versions["bitsandbytes"]!="0.47.0":
        raise SystemExit("Expected bitsandbytes 0.47.0.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("RTX 5090 BF16 unavailable: inspect the CUDA driver.")
    dtype=torch.bfloat16
    layer=bnb.nn.Linear4bit(64,32,compute_dtype=dtype,quant_type="nf4",compress_statistics=True).to("cuda")
    x=torch.randn(2,64,device="cuda",dtype=dtype,requires_grad=True)
    result=layer(x)
    assert result.shape==(2,32) and torch.isfinite(result).all(), "NF4 forward failed"
    result.float().square().mean().backward()
    torch.cuda.synchronize()
    assert x.grad is not None and torch.isfinite(x.grad).all(), "NF4 backward failed"
    c=GRPOConfig(output_dir="/tmp/rtx5090_grpo_check",per_device_train_batch_size=1,
                 gradient_accumulation_steps=4,num_generations=4,generation_batch_size=4,
                 report_to="none",bf16=True,fp16=False)
    assert c.generation_batch_size==4
    print("PASS: RTX 5090 sm_120 CUDA, BF16 NF4 forward/backward, GRPOConfig.",flush=True)

if __name__=="__main__":main()

