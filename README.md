# When Does Domain Adaptation Help Financial RAG?

**Fixed-Budget QLoRA Adaptation and Selective Abstention on `Qwen2.5-7B-Instruct`**  
*CSC5051 Natural Language Processing — Final Project (Track B, Brief B11 · Group 182, CUHK-Shenzhen)*

---

## Research Question & Headline Result

**Question.** Under a matched single-GPU compute budget (90 minutes per route on one NVIDIA A100-PCIE-40GB, seed 42), which post-training stage—**SFT**, **CPT + SFT**, or **SFT + GRPO**—adds the most value for financial QA, and are domain adaptation and **BM25 RAG** substitutes or complements?

**Headline Result.** On the frozen 1,000-question financial test set (`FinQA` + `TAT-QA` + `FinanceBench`), validation-selected **`CPT+SFT+RAG`** reaches **49.66%** domain score (**+14.09 pp** over `Base+RAG` at **35.57%**, and **0.21%** for closed-book `Base`), raises exact accuracy from **33.60%** to **45.00%**, cuts answerable refusal from **12.20%** to **4.20%**, achieves **40/40 (100%)** strict refusal on controlled unanswerable probes, and reduces inference GPU time by **37.4%** (**59.6%** fewer generated tokens). The trade-offs are a **10.80 pp** drop in general accuracy (`MMLU` + `GSM8K`: **79.20% → 68.40%**) and no significant gain on open-ended `FinanceBench` (**+1.33 pp** human-audited, 95% CI crossing zero), where BM25 gold-page retrieval (27.33% any-page hit) remains the bottleneck.

---

## Held-Out Test Summary (`n = 1,540`, `financial-v3`)

| Route | Evidence | Train GPUh | Domain (1,000) | Exact (1,000) | FinQA (400) | TAT-QA (450) | FinanceBench Auto / Human† (150) | General (500) | Unans. Refusal (40) | Inf. GPUh |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | Closed | 0.00 | 0.21% | 0.10% | 0.25% | 0.01% | 0.66% / 2.00% | 79.20% | 40/40 (100%) | 0.651 |
| `base_rag` | BM25 Top-4 | 0.00 | 35.57% | 33.60% | 29.50% | 49.92% | 8.73% / 26.00% | 79.20% | 40/40 (100%) | 1.229 |
| `sft` | Closed | 1.50 | 0.09% | 0.00% | 0.00% | 0.05% | 0.45% / 0.67% | 67.00% | 40/40 (100%) | 0.479 |
| `cpt_sft` | Closed | 1.50 | 0.06% | 0.00% | 0.00% | 0.00% | 0.37% / 0.67% | 68.40% | 40/40 (100%) | 0.451 |
| `sft_grpo` | Closed | 1.50 | 2.03% | 1.20% | 0.25% | 3.98% | 0.91% / 2.00% | 71.40% | 40/40 (100%) | 0.505 |
| **`best_rag` (`cpt_sft`)** | **BM25 Top-4** | **1.50** | **49.66%** | **45.00%** | **40.50%** | **70.88%** | **10.44% / 27.33%** | **68.40%** | **40/40 (100%)** | **0.769** |

- **Gold-Context Oracle (`n = 1,000`)**: `Base` **37.90%** | `SFT` **52.15%** | `CPT+SFT` **50.68%** | `SFT+GRPO` **49.28%**.
- **Validation Selection (`n = 300`, `120 FinQA + 180 TAT-QA`)**: `CPT+SFT+RAG` **60.37%** > `SFT+RAG` **60.21%** > `SFT+GRPO+RAG` **59.62%** > `Base+RAG` **38.96%**.
- † Audit-assisted FinanceBench review: blind AI pre-audit + 100% explicit human adjudication of all 51 borderline cases (borderline Cohen's $\kappa = 0.726$).

---

## Environment & Exact Model Versions

- **Hardware**: 1× NVIDIA A100-PCIE-40GB (Linux)
- **Software**: Python 3.11, PyTorch 2.6.0 + CUDA 12.4, Transformers 4.51.3 (see [`requirements.txt`](requirements.txt))
- **Base Model**: `Qwen/Qwen2.5-7B-Instruct`
- **Pinned Revision**: `a09a35458c702b33eeacc393d103063234e8bc28`
- **Quantization & LoRA**: 4-bit NF4 double quantization, BF16 compute, LoRA $r=16, \alpha=32$ on all 7 attention/MLP projections
- **Random Seed**: `42` (data preparation, training, evaluation, bootstrap)
- **Frozen Data Manifest SHA-256**: `1bbee115fa90acbb5b0d8486ee76d3cfdee803dc88a9213f73d412eb79784e98`
- **Formal Config**: [`configs/qwen7b_a100.json`](configs/qwen7b_a100.json) (exact match with [`results/a100_qwen7b_v3_grpo_refusal/run_config.json`](results/a100_qwen7b_v3_grpo_refusal/run_config.json))

---

## Repository Structure

```text
.
├── configs/                        # Formal A100 config (qwen7b_a100.json) & alternative configs
├── data/
│   ├── DATA_CARD.md                # Dataset documentation
│   ├── manifests/                  # SOURCES_AND_LICENSES.md, download & raw inventory manifests
│   └── experiment/                 # Frozen v3 splits, manifest.json, compressed large JSONL files
├── finance_llm/                    # Core package: training, BM25 retrieval, financial-v3 scorer, GRPO
├── scripts/
│   ├── unpack_data.py              # Reconstructs sft.jsonl & rag_corpus.jsonl + verifies SHA-256
│   ├── setup_gpu.sh                # Linux A100 environment setup
│   └── check_env.py / cpu_integration.py
├── tests/                          # Unit & regression tests for financial-v3 scoring and GRPO
├── notebooks/
│   └── CSC5051_B11_A100_Colab_v3.ipynb
├── results/
│   ├── a100_qwen7b_v3_grpo_refusal/ # stage_comparison.csv/json, selection.json, all 19 eval routes
│   └── logs/                       # Formal Linux run scripts (run_formal_grpo_refusal.sh) & logs
├── human_review/                   # Blind pre-audit, workbook, adjudication exports & summary script
├── requirements.txt                # Pinned Python dependencies
└── V2_REVIEW.md                    # Audit notes from v2 -> v3 protocol upgrade
```

---

## Quick Start & Reproducibility

### 1. Unpack Large Frozen Data Files & Verify Integrity (CPU-only)

To stay well below GitHub's file-size limits without requiring Git LFS, `sft.jsonl` (54.9 MB) and `rag_corpus.jsonl` (232.3 MB) are stored as gzip archives (`sft.jsonl.gz` and `rag_corpus.jsonl.gz.part00/01`). Reconstruct and verify them first:

```bash
python scripts/unpack_data.py
python -m finance_llm.verify          # Verify frozen data SHA-256 & 10 leakage-isolation checks
python -m finance_llm.scoring_audit   # Verify financial-v3 scorer & GRPO reward logic
python -m pytest -q                   # Run unit & regression tests
```

### 2. Reproduce the Full Experiment & Main Table (1× A100-40GB)

```bash
bash scripts/setup_gpu.sh
source .venv/bin/activate

CFG=configs/qwen7b_a100.json
RUN_DIR=runs/a100_qwen7b_v3_grpo_refusal

# Optional: quick smoke test before full run
python -m finance_llm.run all    --config "$CFG" --run "${RUN_DIR}_smoke" --smoke
python -m finance_llm.run oracle --config "$CFG" --run "${RUN_DIR}_smoke" --smoke
python -m finance_llm.smoke_review --run "${RUN_DIR}_smoke"

# Formal matched-budget run (90 min per route + validation, test, oracle)
python -m finance_llm.run all    --config "$CFG" --run "$RUN_DIR"
python -m finance_llm.run oracle --config "$CFG" --run "$RUN_DIR"
```

The main table is written to `<RUN_DIR>/stage_comparison.csv` (archived reference: [`results/a100_qwen7b_v3_grpo_refusal/stage_comparison.csv`](results/a100_qwen7b_v3_grpo_refusal/stage_comparison.csv)). See also [`results/logs/run_formal_grpo_refusal.sh`](results/logs/run_formal_grpo_refusal.sh) for the exact Linux A100 execution script and [`notebooks/CSC5051_B11_A100_Colab_v3.ipynb`](notebooks/CSC5051_B11_A100_Colab_v3.ipynb) for Colab execution.

### 3. Replay the archived FinanceBench audit (CPU only)

Run from the repository root with the dependencies in `requirements.txt` installed. This command writes a separate replay directory and preserves the confirmed exports.

```bash
python human_review/finalize_human_review.py --accept-ai-for-clear --output-dir runs/review_replay
```

The script reads the workbook and the six test folders under `results/a100_qwen7b_v3_grpo_refusal/eval/test`. Use `--eval-dir PATH` to select another copy of these frozen outputs. The flag retains the pre-audit labels for 208 blank high-confidence rows and 40 blank probe checks. All 51 borderline decisions must be explicit. Omit the flag for fully manual review.

Compare `runs/review_replay/human_review_summary.csv` with the [confirmed summary](human_review/confirmed_exports/human_review_summary.csv). The console reports `borderline_only_kappa=0.726` (7 overrides in 51 decisions) separately from agreement including inherited labels. The paired audit difference is +1.33 pp (95% CI [-4.00, +6.67]).

---

## Code-to-Results SHA-256 Verification (10/10 Exact Match)

All 10 core modules in `finance_llm/` match the SHA-256 checksums recorded in [`results/a100_qwen7b_v3_grpo_refusal/run_config.json`](results/a100_qwen7b_v3_grpo_refusal/run_config.json):

| Module | SHA-256 |
| :--- | :--- |
| `finance_llm/answers.py` | `e77bb3a46b0a5ad160c02a4fe381da125411e78b36c9826fc38d708fec9a7752` |
| `finance_llm/artifacts.py` | `8d62450185d7475d170eac521d30d0c8dbd459818ee7d10a245b3ec9142fd06a` |
| `finance_llm/common.py` | `693c4226a3d878a07427bbdace84013f41ccca11a82a18a8beb97e5773a4610f` |
| `finance_llm/eval_progress.py` | `96ef395e26688b797a42d2aec8867354f7602dffce678cd9a62d93edc52ca155` |
| `finance_llm/evaluate.py` | `6acb6a81f446b7dce58c316204f8fc239c460dfab2bdd2c01623cc2eca107f50` |
| `finance_llm/metrics.py` | `9f190e72c9c153370ead4638a72768f358c05e305bf611272c9b9a598e97671d` |
| `finance_llm/modeling.py` | `0834bf624792c5ef13d02552cb3388288f491918af785c769c8a3f15aec0dbcd` |
| `finance_llm/retrieval.py` | `699a0f22d9b44717d39f01f456aa007779082d5a6c52b6cca38fe3a5784c58d0` |
| `finance_llm/run.py` | `9116515da3d72ffd0b78a691cd828266ed8deef2681bab2994b76181ce185e51` |
| `finance_llm/train.py` | `2e4445d47cfffe8673077479582b363ad2a48c2d35d7168658400977b7fd816e` |

*Note: Large binary LoRA adapter weights (`*.safetensors`, ~800 MB total) are omitted from the Git repository to keep it lightweight; all adapter configs, training metrics, and complete prediction logs for all 19 evaluation routes are included.*

---

## License & Acknowledgments

Source dataset provenance and license details are documented in [`data/manifests/SOURCES_AND_LICENSES.md`](data/manifests/SOURCES_AND_LICENSES.md). We thank the CSC5051 teaching team at CUHK-Shenzhen and the maintainers of FinQA, TAT-QA, FinanceBench, GSM8K, MMLU, Qwen2.5, PEFT, TRL, and Transformers.
