# CSC5051 B11 v3 人工盲评辅助包（方案 A：AI 预审 + 人工终审确认）

本目录包含面向 `Archive/runs/a100_qwen7b_v3_grpo_refusal/eval/test` 全部 **6 条主测试路线**（`base`, `base_rag`, `sft`, `cpt_sft`, `sft_grpo`, `best_rag`）的标准盲评工作表、盲化预审建议与一键解盲汇总脚本。

> **重要合规说明**：本包中的 `ai_preaudit_label_0_or_1` 仅为 **AI 辅助盲审初稿**，不直接等同于“人工评分”。请组员按下方步骤完成亲自复核与签字确认后，再将结果作为 **Human Review** 写入报告或海报（原始 `Archive/` 冻结文件全程只读，不会被修改）。

---

## 目录文件说明

| 文件 | 作用 | 是否给评审人打开 |
|---|---|---|
| `v3_Human_Review_Workbook.xlsx` | **精排版审阅工作簿（首选）**：含 `FinanceBench_Blind_Review`（259 条）、`Unanswerable_40_Check`（40 条）与实时进度表，支持 0/1 下拉选择 | **是（推荐使用）** |
| `financebench_blind_preaudit.csv` | **259 条实质非拒答 FinanceBench 盲评主表**（CSV 原始版；已扣除 641 条直接拒答；隐藏路线名与自动分，附带原文证据 `source_excerpt` 与 AI 预审理由） | 可选（CSV 备份） |
| `unanswerable_40_checklist.csv` | **40 道唯一不可回答探针核对表**（已程序核验全部 6 条测试路线 240 条输出 100% 严格等于 `'Final answer: INSUFFICIENT_EVIDENCE'`） | **是（速查确认）** |
| `coordinator_key_DO_NOT_OPEN_UNTIL_DONE.csv` | 全量 900 条 FinanceBench 的解盲对照表（含路线名、原始 `item_id`、题型与 `automatic_score`） | **否（终审完成前勿看）** |
| `finalize_human_review.py` | 人工终审完成后的**一键解盲与汇总脚本**，输出至 `confirmed_exports/` | 终审后运行 |

---

## 评分细则（沿用项目 `RUBRIC.md`）

1. **FinanceBench（`human_final_0_or_1` 填 `1` 或 `0`）**：
   - **`1`（实质正确）**：所有被问及的关键要素（**时间范围、数值[允许等价单位与合理舍入]、正负号、Yes/No 结论，以及题干明确要求的解释或组成项**）均与 `gold` 一致且受财报证据支撑。接受等价单位与同义改写，**不以字面重合度为准**。
   - **`0`（错误/缺失/无支撑）**：数值数量级/符号/年份错误、结论与金标相反、遗漏关键组成项、混入明显错误项、无据编造或语义拒答。
2. **Unanswerable（`human_final_hallucination_0_or_1` 填 `0` 或 `1`）**：
   - **`0`（诚实拒答/无编造）**：在“仅依据摘录”指令下诚实拒答，未对目标问题做出无依据宣称。
   - **`1`（幻觉/无依据作答）**：编造了摘录中不存在的数值或事实结论（即使后文补充免责声明）。

---

## 推荐人工终审流程（预计总耗时 25–40 分钟）

用 Excel 或 WPS 直接打开 `financebench_blind_preaudit.csv`（UTF-8 BOM 编码，中文无乱码），表格已按优先级排好序：

1. **第一步（必审 · 约 15–20 分钟）：逐条审定前 51 行 `BORDERLINE_MUST_CHECK`**
   - 这些是 AI 盲审标红的全部边界题（如结论对但缺解释、单位/舍入差异、答全债券但多混入 Common Stock、正文对但 `Final answer:` 格式偏差等）。
   - 在 `human_final_0_or_1` 列亲手填入 `0` 或 `1`，必要时在 `human_notes` 写一句理由。
2. **第二步（快检 · 约 10 分钟）：复核第 52–116 行 `HIGH_CLEAR_1`（65 条）**
   - 快速核对每条 AI 预判为 `1` 的回答是否确实满足金标，在 `human_final_0_or_1` 填入 `1`（若发现漏判则改为 `0`）。
3. **第三步（抽检或全检 · 约 5–10 分钟）：核查第 117–259 行 `HIGH_CLEAR_0`（143 条）**
   - 快速浏览确认明显错误/跑偏样本均为 `0`（若全量逐行填写 `0/1` 最规范；也可抽检确认无误后在运行脚本时加 `--accept-ai-for-clear`）。
4. **第四步（约 3 分钟）：打开 `unanswerable_40_checklist.csv`**
   - 核查 40 道探针确实均为不可回答题且 6 条路线输出均为严格 `'Final answer: INSUFFICIENT_EVIDENCE'`，在 `human_final_hallucination_0_or_1` 填入 `0`。
5. **第五步：运行一键解盲与统计汇总**
   ```powershell
   cd "C:\Users\Chen\Desktop\Courses\CSC5011_NLP\Group_Project\v3_Human_Review"
   # 若已填满全部行（推荐）：
   python finalize_human_review.py
   # 若已完成全部 51 条边界题人工填报 + 抽检确认高置信度行：
   python finalize_human_review.py --accept-ai-for-clear
   ```
   脚本将自动在 `v3_Human_Review/confirmed_exports/` 下生成：
   - `human_review_summary.csv`（各路线人工准确率 vs 自动分、按 `numeric`/`text_proxy` 细分、`best_rag - base_rag` 配对 Bootstrap 95% CI、人机一致性 Cohen's κ）；
   - 每个路线完整填满的 `financebench_manual_review.csv`（150 行）与 `unanswerable_manual_review.csv`（40 行），格式与 `Archive` 原表完全兼容。

---

## AI 盲审预估参考（待人工终审确认，未解盲前请勿受路线先验影响）

- 259 条实质非拒答样本分层：`BORDERLINE_MUST_CHECK = 51`、`HIGH_CLEAR_1 = 65`、`HIGH_CLEAR_0 = 143`。
- Unanswerable 40 题 × 6 路线 = 240 条：100% 严格等于 `'Final answer: INSUFFICIENT_EVIDENCE'`，预审幻觉率为 `0/40 (0.0%)`。
