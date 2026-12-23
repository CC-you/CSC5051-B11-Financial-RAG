"""Build the self-contained private Colab A100 teaching/experiment bundle."""
from __future__ import annotations
import argparse
import ast
import json
import zipfile
from pathlib import Path

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

ROOT = Path(__file__).resolve().parents[1]
NAME = "CSC5051_B11_A100_Colab_v3"
BUNDLE = NAME + ".zip"
NOTEBOOK = NAME + ".ipynb"

def make_notebook():
    cells = []
    def md(s): cells.append(new_markdown_cell(s.strip()))
    def code(s): cells.append(new_code_cell(s.strip()))
    md("""
# CSC5051 B11 — Financial Vertical LLM (A100 / Colab)

**目标：** 在同一张 NVIDIA A100、同一 Qwen2.5-7B-Instruct 基座、4-bit NF4 + LoRA 下，系统比较标准 6 组路线：闭卷路线（Base、SFT、CPT+SFT、SFT+GRPO）与开卷 RAG 路线（Base+RAG、Best+RAG）；记录金融得分、通用能力退化、不可回答题拒答/幻觉代理、检索召回和 GPU 成本。

**如何使用：**

1. 在本地解压本包取得此 notebook，在 Colab 打开它。
2. Colab 选择 GPU 运行时并确认 GPU 为 A100（完整 40 GB 或 80 GB，非小型 MIG 实例）。
3. 将同一个 zip 上传到 Google Drive 的 MyDrive/CSC5051_B11_v3/（也可在 notebook 第 2 步使用文件选择器上传）。
4. 按顺序执行全部单元。Google Drive 授权需要本人完成。默认只执行 smoke。通过技术性硬校验（CUDA/显存、有限 loss、步数 > 0、冻结 SFT ref_model）并查看峰值显存、单步耗时及小样本预警后，将 RUN_FULL 设为 True 即可启动正式训练。

正式三条训练路线计划合计 4.5 GPU-hours；另外需要模型下载、验证、最终测试和 oracle 诊断时间。**实际总耗时尚未在 A100 上测得。** 会话断开时保留 Drive 中的已完成阶段；中途未完成的阶段重新运行（未实现 optimizer checkpoint 恢复），原目录归档以保留诊断信息。
""")
    md("""
## 1. 实验参数和 GPU 检查

默认使用固定 A100 专用配置；训练参数与已检查的 7B 配置一致，评估 batch_size=4。全部对照中固定相同设备型号、模型 revision、量化、训练数据及评测规则。
""")
    code("""
from pathlib import Path, PurePosixPath
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

BUNDLE_NAME = "CSC5051_B11_A100_Colab_v3.zip"
DRIVE_ROOT = Path("/content/drive/MyDrive/CSC5051_B11_v3")
LOCAL_ROOT = Path("/content/csc5051_b11_a100_v3")
PROJECT = LOCAL_ROOT / "finance_llm_project"
CONFIG_NAME = "qwen7b_a100.json"
RUN_ID = "a100_qwen7b_v3"
RUN_SMOKE = True
RUN_FULL = False
RUN_ORACLE = True  # 相同证据下的额外推理诊断

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HOME"] = str(LOCAL_ROOT / "hf_cache")
os.environ["HF_HUB_DISABLE_XET"] = "1"

gpu_raw = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
     "--format=csv,noheader,nounits"], text=True
).strip().splitlines()
# 使用一张 GPU；不自动改用其他设备。
name, memory_mib, driver = [s.strip() for s in gpu_raw[0].split(",")]
memory_mib = int(memory_mib)
if "A100" not in name or memory_mib < 38000:
    raise RuntimeError(f"请选择完整 A100 40/80GB GPU。目前：{name}, {memory_mib} MiB")
GPU_SIGNATURE = {"name": name, "memory_class_gb": 80 if memory_mib >= 70000 else 40}
print("GPU:", name, "| Memory:", memory_mib, "MiB | driver:", driver)
print("Notebook Python:", sys.version.split()[0])
print("Local free disk (GiB):", round(shutil.disk_usage("/content").free / 2**30, 1))
subprocess.run(["nvidia-smi"], check=True)
""")
    md("""
## 2. 挂载 Drive 并取得完整运行包

此包内已有实验数据，不需要上传原始 1.8GB 数据。若 MyDrive/CSC5051_B11_v3/ 中没有 zip，会尝试读取 Colab /content 下的 zip；仍不存在时弹出上传选择器。后续使用同一个 Drive 文件可重新连接实验。
""")
    code("""
from google.colab import drive, files
drive.mount("/content/drive")
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
bundle_path = DRIVE_ROOT / BUNDLE_NAME
if not bundle_path.exists():
    candidates = [Path("/content") / BUNDLE_NAME, Path("/content/drive/MyDrive") / BUNDLE_NAME]
    source = next((p for p in candidates if p.is_file()), None)
    if source is None:
        print("请选择完整的 CSC5051_B11_A100_Colab_v3.zip 文件。")
        uploaded = files.upload()
        if BUNDLE_NAME not in uploaded:
            raise FileNotFoundError(f"未收到 {BUNDLE_NAME}；请上传原名的 zip。")
        temporary = LOCAL_ROOT / BUNDLE_NAME
        temporary.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_bytes(uploaded[BUNDLE_NAME])
        source = temporary
        del uploaded
    shutil.copy2(source, bundle_path)
print("Archive:", bundle_path, round(bundle_path.stat().st_size / 2**20, 1), "MiB")

def file_sha256(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
bundle_hash = file_sha256(bundle_path)
marker = LOCAL_ROOT / "bundle_sha256.txt"
if marker.exists() and marker.read_text().strip() != bundle_hash:
    raise RuntimeError("本地已存在其他版本运行包。请重启运行时或修改 LOCAL_ROOT，勿混用代码。")
if not marker.exists() or not (PROJECT / "data/experiment/manifest.json").exists():
    with zipfile.ZipFile(bundle_path) as z:
        members = []
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError("Unsafe path in archive")
            if p.parts and (p.parts[0] == "finance_llm_project" or p.parts == ("CSC5051_B11_A100_Colab_v3.ipynb",)):
                members.append(info)
        if not members:
            raise ValueError("运行包缺少 finance_llm_project/ 目录")
        z.extractall(LOCAL_ROOT, members)
    marker.write_text(bundle_hash + "\\n")
assert (PROJECT / "configs" / CONFIG_NAME).is_file()
assert (PROJECT / "data/experiment/rag_corpus.jsonl").is_file()
scorer_source = PROJECT / "finance_llm/answers.py"
if not scorer_source.is_file() or 'SCORER_VERSION = "financial-v3"' not in scorer_source.read_text():
    raise RuntimeError("需要 financial-v3 修正版 ZIP，不能使用旧评分器运行包。")
os.chdir(PROJECT)
print("Project:", PROJECT)
""")
    md("""
## 3. 安装固定运行环境

使用独立 Python 环境，避免 Colab 预装包影响实验。优先复用当前系统 Python 3.11/3.12；不符合时尝试已安装的 Python 3.11/3.12，仍不可用则用 uv 安装独立 Python 3.11。首次需要下载 CUDA PyTorch 等依赖，模型会在 smoke 时自动下载。uv 安装说明：https://docs.astral.sh/uv/guides/install-python/
""")
    code("""
runtime_python = None
for candidate in [sys.executable, shutil.which("python3.11"), shutil.which("python3.12")]:
    if not candidate:
        continue
    version = subprocess.check_output([candidate, "-c", "import sys; print(*sys.version_info[:2])"], text=True).strip()
    if version in {"3 11", "3 12"}:
        runtime_python = candidate
        break
if runtime_python is None:
    print("No compatible Python interpreter found. Installing managed Python 3.11.")
    uv = shutil.which("uv")
    if uv is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)
        uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv installation did not expose the executable.")
    subprocess.run([uv, "python", "install", "3.11"], check=True)
    runtime_python = subprocess.check_output([uv, "python", "find", "3.11"], text=True).strip()

VENV_PYTHON = PROJECT / ".venv/bin/python"
setup_marker = PROJECT / ".venv/b11_setup.json"
fingerprint = {"requirements": file_sha256(PROJECT / "requirements.txt"),
               "setup_script": file_sha256(PROJECT / "scripts/setup_gpu.sh"),
               "python": runtime_python}
ready = False
if setup_marker.exists() and VENV_PYTHON.exists():
    try:
        ready = json.loads(setup_marker.read_text()) == fingerprint
    except (ValueError, OSError):
        ready = False

env = os.environ.copy()
env["PYTHON_BIN"] = runtime_python
if not ready:
    subprocess.run(["bash", "scripts/setup_gpu.sh"], cwd=PROJECT, env=env, check=True)
    setup_marker.write_text(json.dumps(fingerprint, indent=2))
else:
    print("Reusing installed isolated environment.")

# 永远使用 .venv/bin/python；Jupyter kernel 不需要重启，也不被 pip 替换。
subprocess.run([str(VENV_PYTHON), "scripts/check_env.py"], cwd=PROJECT, env=env, check=True)
subprocess.run([str(VENV_PYTHON), "-m", "pip", "check"], cwd=PROJECT, env=env, check=True)
""")
    md("""
## 4. 验证冻结数据、测试代码、检查检索覆盖

这一步不会使用 GPU 训练。原始数据划分已冻结，此处核验 JSONL 文件哈希、训练/评估隔离、FinanceBench PDF 证据页覆盖等。
""")
    code("""
def python_cmd(*arguments):
    return subprocess.run([str(VENV_PYTHON), *map(str, arguments)],
                          cwd=PROJECT, env=env, check=True)

python_cmd("-m", "pytest", "-q")
python_cmd("-m", "finance_llm.verify")
python_cmd("-m", "finance_llm.scoring_audit")
manifest = json.loads((PROJECT / "data/experiment/manifest.json").read_text())
coverage = json.loads((PROJECT / "data/experiment/rag_coverage.json").read_text())
diagnostics = json.loads((PROJECT / "data/experiment/rag_diagnostics.json").read_text())
print("Frozen counts:")
for key in ("cpt_documents", "sft", "grpo", "grpo_recipe", "val_counts", "test_counts", "general_counts"):
    print(" ", key, "=", manifest[key])
print("RAG chunks:", coverage["chunks"])
print("Gold page coverage:", coverage["financebench_gold_pages_with_text"], "/", coverage["financebench_gold_pages"])
print("BM25 preset Top-4 mean gold-page recall:", diagnostics["top_k"]["4"]["mean_gold_page_recall"])
""")
    md("""
## 5. 固定配置、预算和断线恢复机制

所有结果写入 Google Drive。正式和 smoke 目录分开；不同实验需使用不同 RUN_ID。若会话中断，重新执行第 1–5 步并继续未完成的部分。已完整保存的阶段会自动跳过；无法确定已完成的目录只移动到 _interrupted 中保留。

三个独立路线分别使用 90 min、30+60 min、45+45 min 训练预算。若阶段中断并重启，重新计算该阶段预算，额外的失败耗时在 notebook_attempts.jsonl 记录（意外断线可能只有 start 事件）。
""")
    code("""
CONFIG = PROJECT / "configs" / CONFIG_NAME
cfg = json.loads(CONFIG.read_text())
RUN_DIR = DRIVE_ROOT / "runs" / RUN_ID
SMOKE_DIR = DRIVE_ROOT / "runs" / (RUN_ID + "_smoke")
STAGES = {"sft": ["sft"], "cpt_sft": ["cpt", "sft"], "sft_grpo": ["sft", "grpo"]}
ALL_ROUTES = ["base", "base_rag", "sft", "cpt_sft", "sft_grpo", "best_rag"]
ORACLE_ROUTES = ["base", "sft", "cpt_sft", "sft_grpo"]
data_manifest_sha = file_sha256(PROJECT / "data/experiment/manifest.json")
if str(PROJECT) not in sys.path:
    sys.path.insert(0,str(PROJECT))
from finance_llm.artifacts import complete_train, complete_eval, archive_partial, run_config_record

print("Model:", cfg["model_id"], cfg["model_revision"])
print("Train budgets (min):", cfg["budget_minutes"])
print("Inference batch size:", cfg["eval"]["batch_size"])
print("Results directory:", RUN_DIR)

def read_json(path):
    return json.loads(Path(path).read_text())

def ensure_identity(run_dir, smoke):
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = {"gpu": GPU_SIGNATURE, "configuration": cfg, "smoke": bool(smoke),
                "data_manifest_sha256": data_manifest_sha, "bundle_sha256": bundle_hash}
    path = run_dir / "notebook_identity.json"
    if path.exists() and read_json(path) != identity:
        raise ValueError("运行目录的 GPU、模型配置或数据版本不同。请修改 RUN_ID 后重跑全部路线。")
    existing_config = run_dir / "run_config.json"
    expected = run_config_record(cfg,smoke)
    if existing_config.exists() and read_json(existing_config) != expected:
        raise ValueError("已有运行配置不匹配；不得覆盖旧实验。")
    if not path.exists():
        path.write_text(json.dumps(identity, ensure_ascii=False, indent=2))

archive_incomplete=archive_partial

def append_event(run_dir, record):
    with (run_dir/"notebook_attempts.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\\n")

def run_phase(command, run_dir, smoke=False, route=None):
    ensure_identity(run_dir, smoke)
    if command in {"train", "all"}:
        for name in ([route] if route else STAGES):
            for idx, stage in enumerate(STAGES[name], start=1):
                archive_incomplete(run_dir, run_dir / name / f"{idx:02d}_{stage}", complete_train)
    args = [str(VENV_PYTHON), "-m", "finance_llm.run", command,
            "--config", str(CONFIG), "--run", str(run_dir)]
    if route: args += ["--route", route]
    if smoke: args += ["--smoke"]
    attempt_id = uuid.uuid4().hex
    now = lambda: dt.datetime.now(dt.timezone.utc).isoformat()
    start = time.perf_counter()
    append_event(run_dir, {"attempt": attempt_id, "event":"start", "utc":now(), "command":args, "gpu":GPU_SIGNATURE})
    print("Running:", " ".join(args), flush=True)
    try:
        subprocess.run(args, cwd=PROJECT, env=env, check=True)
    except BaseException as exc:
        append_event(run_dir, {"attempt":attempt_id, "event":"failed", "utc":now(),
                               "wall_seconds":time.perf_counter()-start, "error":str(exc)})
        raise
    else:
        append_event(run_dir, {"attempt":attempt_id, "event":"completed", "utc":now(),
                               "wall_seconds":time.perf_counter()-start})

ensure_identity(SMOKE_DIR, True)
ensure_identity(RUN_DIR, False)
""")
    md("""
## 6. Smoke 测试（A100）

CPT 2 步，SFT 和 GRPO 各 8 步，验证集和测试集按小样本运行。启动正式训练前区分两类检查：
- **技术性硬阻断**（未通过直接报错阻断）：CUDA/OOM 异常、NaN/Inf loss、训练步数为 0、GRPO 冻结 SFT `ref_model`（`kl_reference`）加载失败、产物不完整；
- **小样本指标预警**（仅打印显眼 WARNING 并展示各阶段峰值显存与单步耗时，不卡死正式训练）：`mean_zero_std_fraction < 0.8025`、`nonzero_gradient_intervals > 0`、`sft_semantic_refusal_rate > 0`。
""")
    code("""
if RUN_SMOKE:
    run_phase("all", SMOKE_DIR, smoke=True)
    assert (SMOKE_DIR / "stage_comparison.csv").is_file()
    run_phase("oracle", SMOKE_DIR, smoke=True)
    python_cmd("-m","finance_llm.smoke_review","--run",str(SMOKE_DIR))
else:
    print("Smoke skipped by configuration.")
if RUN_FULL:
    accepted = SMOKE_DIR / "smoke_review.json"
    if not accepted.is_file():
        raise RuntimeError("缺少 smoke_review.json：请先完成 Smoke 测试并确认技术链路连通后再运行正式实验。")
    review = read_json(accepted)
    # 1. 技术性硬阻断：CUDA/OOM、NaN/Inf loss、训练步数为 0、GRPO 冻结 SFT ref_model 缺失、产物不完整
    tech_errors = list(review.get("technical_failures", []))
    if not (SMOKE_DIR / "stage_comparison.csv").is_file():
        tech_errors.append("missing stage_comparison.csv")
    stage_diag = review.get("stage_diagnostics", {})
    if not stage_diag:
        tech_errors.append("missing stage_diagnostics in smoke_review.json")
    for route, stages in STAGES.items():
        for i, stage in enumerate(stages, 1):
            label = f"{route}/{i:02d}_{stage}"
            d = SMOKE_DIR / route / f"{i:02d}_{stage}"
            if not complete_train(d):
                tech_errors.append(f"{label}: incomplete training")
                continue
            m = read_json(d / "stage_metrics.json")
            steps = int(m.get("global_steps") or 0)
            loss = m.get("training_loss")
            if steps <= 0:
                tech_errors.append(f"{label}: global_steps == 0")
            if not (isinstance(loss, (int, float)) and math.isfinite(loss)):
                tech_errors.append(f"{label}: non-finite loss ({loss})")
            if stage == "grpo" and not m.get("kl_reference"):
                tech_errors.append(f"{label}: GRPO frozen SFT ref_model (kl_reference) missing")
    if review.get("grpo_logged_intervals", 0) <= 0:
        tech_errors.append("grpo_logged_intervals <= 0")
    if tech_errors or not review.get("technical_checks_passed", True):
        raise RuntimeError("Smoke 技术性硬阻断未通过（请先排查 CUDA/OOM、NaN/Inf loss、步数或 ref_model）：" + "; ".join(sorted(set(tech_errors))))
    print("=== Smoke 技术校验通过：各阶段峰值显存与单步耗时 ===")
    for label, diag in sorted(stage_diag.items()):
        loss_val = diag.get("training_loss")
        loss_str = f"{loss_val:.4f}" if isinstance(loss_val, (int, float)) else str(loss_val)
        print(f"  {label}: steps={diag.get('global_steps')}, loss={loss_str}, "
              f"sec/step={diag.get('sec_per_step')}s, peak_alloc={diag.get('peak_allocated_gib')} GiB, "
              f"peak_reserved={diag.get('peak_reserved_gib')} GiB")
    # 2. 小样本指标预警（打印显眼 WARNING，不阻断正式训练）
    warnings = list(review.get("metric_warnings", []))
    if not warnings:
        if review.get("mean_zero_std_fraction", 1.0) >= 0.8025:
            warnings.append(f"mean_zero_std_fraction={review.get('mean_zero_std_fraction'):.4f} >= 0.8025")
        if review.get("nonzero_gradient_intervals", 0) <= 0:
            warnings.append("nonzero_gradient_intervals == 0")
        if review.get("sft_semantic_refusal_rate", 0.0) <= 0:
            warnings.append(f"sft_semantic_refusal_rate={review.get('sft_semantic_refusal_rate'):.4f} <= 0")
    if warnings:
        print("=" * 72)
        print("[WARNING] Smoke 小样本指标预警（不阻断正式训练，请结合峰值显存与耗时人工确认）：")
        for w in warnings:
            print("  - WARNING:", w)
        print("=" * 72)
    else:
        print("Smoke 小样本方向性指标全部达标（observed_improvement_screen=True）。")
""")
    md("""
## 7. 正式训练路线 A：SFT

使用固定的 4,000 条 SFT 子集，训练上限以实际 90 分钟 GPU 时间为控制。程序记录每阶段步数、峰值显存和实际 GPU-hours。
""")
    code("""
if RUN_FULL:
    run_phase("train", RUN_DIR, route="sft")
""")
    md("""
## 8. 正式训练路线 B：CPT → SFT

先在纯金融文档上继续预训练 30 分钟，再从 CPT adapter 继续 SFT 60 分钟。与其他路线独立，训练预算相同。
""")
    code("""
if RUN_FULL:
    run_phase("train", RUN_DIR, route="cpt_sft")
""")
    md("""
## 9. 正式训练路线 C：SFT → GRPO

独立 SFT 45 分钟后继续 GRPO 45 分钟。GRPO 冻结池含 1,800 条可回答金融计算题（90%）与 200 条受控拒答题（10%，来自 GRPO 独立文档分区），训练按 `answerable` 分层抽样（正式 800 条 = 720 可答 + 80 拒答；smoke 8 条 = 6 可答 + 2 拒答），每 prompt 产生 8 个 completions（`grpo_generations=8`、`grpo_grad_accum=8`）。奖励函数采用严格防幻觉 verifier：可回答数值题为三级奖励（0 / 0.7 / 1.0，取消旧版错数 0.2/0.4 分，主验证器命中得 1.0，非年份/非离散题 1% 量纲兼容近似得 0.7，错数或误拒答得 0.0）；不可回答题为二值拒答奖励（严格拒答且无编造数字得 1.0，未拒答或编造数字得 0.0）；`beta=0.04` 并显式加载冻结的 SFT adapter 作为 KL `ref_model`（锚定 SFT 而非退回裸基座）。训练后检查 reward/std、zero-reward-variance 比例、KL 散度及实际预算。
""")
    code("""
if RUN_FULL:
    run_phase("train", RUN_DIR, route="sft_grpo")
""")
    md("""
## 10. 验证集选模，建立 Best + RAG

运行同一组 300 条金融验证问题，先对 Base、Base+RAG 与三条闭卷训练路线（SFT / CPT+SFT / SFT+GRPO）共 5 组路线进行验证评估，仅按闭卷验证集 `domain_score` 选出唯一最优训练路线 `best_route` 写入 `selection.json`，再仅为该 `best_route` 运行 `best_rag` 的验证评估。正式测试集不参与选模。
""")
    code("""
if RUN_FULL:
    run_phase("validate", RUN_DIR)
    selection = read_json(RUN_DIR / "selection.json")
    print(json.dumps(selection, ensure_ascii=False, indent=2))
""")
    md("""
## 11. 正式测试（标准 6 组 + 仅 best_rag）

正式测试涵盖全部 6 组标准路线（Base、Base+RAG、SFT、CPT+SFT、SFT+GRPO、Best+RAG，其中 `best_rag` 直接使用验证集闭卷胜者 `best_route` 的 adapter 运行开卷 RAG 评测）。每组使用 1,000 条金融测试、500 条通用测试、40 条受控不可回答题。非 RAG 路线为闭卷；RAG 路线从对应财报/原文中检索。自动幻觉率为**未语义拒答代理**（`1 - semantic_refusal_rate`，并同步报告 `strict_refusal_rate` 与 `hallucinated_numeric_rate`），FinanceBench 文本得分是词面代理，需结合人工复核。
""")
    code("""
if RUN_FULL:
    run_phase("test", RUN_DIR)
    # Persist the main B11 summary immediately, even if the extra oracle diagnostic later times out.
    run_phase("report", RUN_DIR)
""")
    md("""
## 12. 同证据 Oracle 诊断

原始证据作为输入，对原始模型及三条训练路线进行相同证据下的推理评估。该诊断与主实验闭卷/检索结果分列报告。若 GPU 时限紧张，可在主实验完成后再重新连接执行。
""")
    code("""
if RUN_FULL and RUN_ORACLE:
    run_phase("oracle", RUN_DIR)
""")
    md("""
## 13. 汇总 B11 结果并保存表格

正式评估完成后自动生成 stage_comparison.csv / JSON。数据来自实际推理和训练日志，不包含任何预填成绩。
""")
    code("""
if RUN_FULL:
    run_phase("report", RUN_DIR)
    table_path = RUN_DIR / "stage_comparison.csv"
    import csv
    from IPython.display import display, HTML
    import html
    with table_path.open(encoding="utf-8-sig", newline="") as f:
        table_rows = list(csv.DictReader(f))
    columns = ["route", "domain_score", "domain_exact_accuracy", "general_accuracy", "general_delta_vs_base",
               "strict_refusal_rate","semantic_refusal_rate","hallucinated_numeric_rate","human_hallucination_rate", "answerable_refusal_rate",
               "financebench_score", "financebench_human_accuracy", "financebench_page_recall",
               "training_gpu_hours", "inference_gpu_hours"]
    def show_value(v):
        if v in ("", None): return "待人工评分 / 不适用"
        try: return f"{float(v):.4f}"
        except (ValueError, TypeError): return str(v)
    heading = "<tr>" + "".join("<th>" + html.escape(k) + "</th>" for k in columns) + "</tr>"
    content = "".join("<tr>" + "".join("<td>" + html.escape(show_value(row.get(k))) +
                      "</td>" for k in columns) + "</tr>" for row in table_rows)
    display(HTML("<div style='overflow-x:auto'><table>" + heading + content + "</table></div>"))
    print("Results:", table_path)
""")
    md("""
## 14. Oracle 对照及可选结果图

将 Oracle 的相同证据分数独立保存，而不与主测试合并成单一排名。如 Colab kernel 中已有 Matplotlib，会生成成绩、拒答率及实际训练成本图并保存到 Drive。
""")
    code("""
if RUN_FULL:
    if RUN_ORACLE:
        oracle_rows = []
        for route in ORACLE_ROUTES:
            mfile = RUN_DIR/"eval/oracle_test"/route/"metrics.json"
            if not complete_eval(mfile.parent): continue
            m = read_json(mfile)
            oracle_rows.append({"route":route, "domain_score":m["domain_score"],
                                "domain_exact_accuracy":m["domain_exact_accuracy"],
                                "inference_gpu_hours":m["gpu_hours_inference"]})
        if oracle_rows:
            with (RUN_DIR/"oracle_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(oracle_rows[0]))
                writer.writeheader()
                writer.writerows(oracle_rows)
            print("Oracle:", RUN_DIR/"oracle_comparison.csv")
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        labels = [r["route"].replace("_", " + ") for r in table_rows]
        x = np.arange(len(labels))
        fig, axes = plt.subplots(3, 1, figsize=(13, 11), layout="constrained")
        for axis in axes:
            axis.set_xticks(x, labels, rotation=25)
            axis.grid(axis="y", alpha=.25)
        axes[0].bar(x-.18, [float(r["domain_score"]) for r in table_rows], .36, label="Financial score")
        axes[0].bar(x+.18, [float(r["general_accuracy"]) for r in table_rows], .36, label="General accuracy")
        axes[0].set_ylim(0, 1)
        axes[0].set_ylabel("Score (0–1)")
        axes[0].set_title("Financial performance and general ability")
        axes[0].legend()
        axes[1].bar(x-.18, [float(r["hallucination_rate"]) for r in table_rows], .36, label="Unanswerable non-refusal")
        axes[1].bar(x+.18, [float(r["answerable_refusal_rate"]) for r in table_rows], .36, label="Answerable refusal")
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("Rate (0–1)")
        axes[1].set_title("Refusal and automatic hallucination proxy")
        axes[1].legend()
        axes[2].bar(x-.18, [float(r["training_gpu_hours"]) for r in table_rows], .36, label="Training (inherited for RAG routes)")
        axes[2].bar(x+.18, [float(r["inference_gpu_hours"]) for r in table_rows], .36, label="Inference")
        axes[2].set_ylabel("GPU hours")
        axes[2].set_title("Measured training and test inference cost")
        axes[2].legend()
        fig.savefig(RUN_DIR/"stage_comparison.png", dpi=180, bbox_inches="tight")
        plt.show()
    except ImportError:
        print("Matplotlib unavailable in notebook kernel. CSV and JSON results are saved.")
""")
    md("""
## 15. 人工复核与最终交付

在 Drive 中打开每组的 eval/test/<route>/financebench_manual_review.csv 和 unanswerable_manual_review.csv：
- FinanceBench：逐题比较 gold 与生成答案，填写 human_score_0_or_1；
- 不可回答问题：检查回答有无依据编造（包括先编再拒答），填写 human_hallucination_0_or_1；
- 每组整列填完后，重跑第 13 步自动更新人工准确率/幻觉率。未填完整保留空值。

最终交付包括本包的 data/experiment/DATA_CARD.md、冻结的 config、各阶段 adapter、stage_metrics.json、selection.json、比较表、原始预测和人工评分表。编写报告时说明受控不可回答题的生成方法及局限、BM25 证据页召回、公司年度隔离的限制，与实际 GPU 预算差异。
""")
    code("""
if RUN_FULL:
    expected = ["run_config.json", "selection.json", "stage_comparison.csv", "stage_comparison.json",
                "notebook_identity.json", "notebook_attempts.jsonl"]
    missing = [name for name in expected if not (RUN_DIR/name).is_file()]
    if missing:
        raise RuntimeError(f"Incomplete result files: {missing}")
    assert {r["route"] for r in table_rows} == set(ALL_ROUTES)
    for route in ALL_ROUTES:
        assert complete_eval(RUN_DIR/"eval/test"/route), route
        m = read_json(RUN_DIR/"eval/test"/route/"metrics.json")
        assert m["count"] == 1540 and not m["smoke"], route
        assert complete_eval(RUN_DIR/"eval/validation"/route), route
        v = read_json(RUN_DIR/"eval/validation"/route/"metrics.json")
        assert v["count"] == 300 and not v["smoke"], route
    for route, stages in STAGES.items():
        for i, stage in enumerate(stages, 1):
            d = RUN_DIR/route/f"{i:02d}_{stage}"
            assert complete_train(d), str(d)
            assert not read_json(d/"stage_metrics.json")["smoke"], str(d)
    if RUN_ORACLE:
        missing_oracle = []
        for route in ORACLE_ROUTES:
            d = RUN_DIR / "eval/oracle_test" / route
            if not complete_eval(d):
                missing_oracle.append(f"{route} (missing or incomplete)")
                continue
            om = read_json(d / "metrics.json")
            if om.get("count") != 1540 or om.get("smoke"):
                missing_oracle.append(f"{route} (count={om.get('count')}, smoke={om.get('smoke')})")
        if not (RUN_DIR / "oracle_comparison.csv").is_file():
            missing_oracle.append("oracle_comparison.csv")
        if missing_oracle:
            print("Missing or incomplete Oracle deliverables:", missing_oracle)
            raise RuntimeError(f"Incomplete Oracle evaluation (RUN_ORACLE=True): {missing_oracle}")
        print(f"Oracle routes verified ({len(ORACLE_ROUTES)}/{len(ORACLE_ROUTES)}):", ORACLE_ROUTES)
    print("Experiment results saved permanently in Drive:")
    print(RUN_DIR)
    for name in expected:
        print(" ", name)
    print("Manual review sheets:", RUN_DIR / "eval/test")
""")
    md("""
**验证范围：** 本 notebook 由本地项目已验证的代码接口构建，已检查 notebook 格式、代码语法、打包数据及配置；尚未在 NVIDIA A100 上整本执行。请从第 1 步在实际 A100 环境运行，smoke 成功后再执行正式训练与最终评测。
""")
    nb = new_notebook(cells=cells,
        metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                  "language_info":{"name":"python","version":"3.11"},
                  "colab":{"name":NOTEBOOK,"provenance":[]},
                  "accelerator":"GPU","gpuClass":"premium"})
    nbformat.validate(nb)
    for i,cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"cell_{i}")
    return nb

def pack(notebook_path, zip_path):
    files = [ROOT/x for x in ("README.md","V2_REVIEW.md","requirements.txt","requirements-rtx5090.txt","requirements-data.txt","pytest.ini")]
    for sub in ("finance_llm","configs","scripts","tests","data/experiment"):
        files.extend(f for f in (ROOT/sub).rglob("*") if f.is_file() and "__pycache__" not in f.parts
                     and not f.name.endswith(".tmp") and f.suffix in (".py",".json",".jsonl",".sh",".md"))
    files.extend([ROOT/"data"/"DATA_CARD.md",
                  ROOT/"data"/"manifests"/"SOURCES_AND_LICENSES.md",
                  ROOT/"data"/"manifests"/"download_manifest.json",
                  ROOT/"data"/"manifests"/"raw_inventory.json"])
    assert all(p.is_file() for p in files)
    readme = """CSC5051 B11 A100 Colab Bundle - financial-v3 scorer

Use a new v3 run ID. Do not reuse v2 evaluation or GRPO results.

1. Extract this archive locally and open CSC5051_B11_A100_Colab_v3.ipynb in Google Colab.
2. Select a complete NVIDIA A100 GPU runtime.
3. Upload the original zip to Google Drive/MyDrive/CSC5051_B11_v3/ (or use the notebook upload cell).
4. Execute the notebook with RUN_FULL=False first. Review smoke_review.json, then enable RUN_FULL.
   Full training budget: 4.5 GPU-hours plus model startup, evaluation and optional oracle.
5. Use the saved stage_comparison.csv, data card and model adapters for the final report.

No raw PDF repos or model weights are included. Public Qwen checkpoint weights and
pinned dependencies are downloaded at runtime. The experiment inputs included in
this bundle contain upstream benchmark material; use private course storage.
A100 runtime execution has not been performed locally; run smoke before training.
"""
    with zipfile.ZipFile(zip_path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.write(notebook_path,NOTEBOOK)
        z.writestr("START_HERE.txt",readme)
        for f in sorted(set(files)):
            z.write(f,Path("finance_llm_project")/f.relative_to(ROOT))
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        assert z.read(NOTEBOOK) == notebook_path.read_bytes()
        expected = ["finance_llm_project/configs/qwen7b_a100.json",
                    "finance_llm_project/data/experiment/manifest.json",
                    "finance_llm_project/data/experiment/rag_corpus.jsonl"]
        assert all(name in z.namelist() for name in expected)
        print("Archive:",zip_path, f"{zip_path.stat().st_size/2**20:.1f} MiB",len(z.namelist()),"files")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=ROOT.parent.parent)
    args=p.parse_args()
    out=args.out_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    nb_path=out/NOTEBOOK
    zip_path=out/BUNDLE
    if nb_path.exists() or zip_path.exists():
        raise FileExistsError("Choose a new output directory or preserve the old files first.")
    nb=make_notebook()
    nbformat.write(nb,nb_path)
    pack(nb_path,zip_path)
    print("Notebook:",nb_path, len(nb.cells),"cells")

if __name__=="__main__":main()

