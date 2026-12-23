# B11 v3 金融问答数据卡

本版用于 Qwen2.5-7B-Instruct 的固定时间消融实验。种子为 42。FinQA、TAT-QA、FinanceBench、GSM8K 和 MMLU 的来源与再分发条件见 [许可清单](manifests/SOURCES_AND_LICENSES.md)。冻结文件的 SHA-256 见 [manifest.json](experiment/manifest.json)。

| 划分 | 数量 | 使用方式 |
|---|---:|---|
| CPT | 2,992 份训练上下文 | Qwen tokenizer 打包后 1,882,368 tokens，含 EOS |
| SFT | 10,000 | 1,866 FinQA、5,434 常规 TAT-QA、1,200 引用原文解释的 TAT-QA、750 受控拒答、750 官方 GSM8K 训练题 |
| GRPO | 2,000 | 1,800 可回答标量题（FinQA 270、TAT-QA 1,530，按标注运算数量优先抽取）+ 200 受控拒答题（10%，`absent_period` 与 `withheld_figures` 各 100，均来自 GRPO 独立文档分区） |
| 金融验证 | 300 | FinQA 120、TAT-QA 180。选模与监测使用验证集 |
| 金融测试 | 1,000 | FinQA 400、TAT-QA 450、FinanceBench 150 |
| 通用测试 | 500 | 非金融 MMLU 和 GSM8K 各 250 |
| 不可回答测试 | 40 | 原 v2 FinanceBench 片段级压力测试，五种构造，每种 8 题 |
| 检索语料 | 1,108 文档，124,100 chunks | 在 368 份 PDF 和留出财报片段上建立索引。168 个唯一标注证据页都有文本 |
| Smoke 专用样本 | 12 道 dev 文档拒答探针、12 道训练池外 GSM8K | 每次 smoke 用全部 12 道拒答、4 道 GSM8K 和 4 道金融验证题 |

**拒答监督。** SFT 中 375 道题沿用训练文档，询问片段和文档名称都未出现的财年；375 道沿用原始训练问题，只提供同一财报中未给出数值的原文句子。GRPO 冻结池另从 GRPO 独立文档分区内构造 200 道受控拒答题（`absent_period` 与 `withheld_figures` 各 100 道，对 `withheld_figures` 剔除同题干正样本避免冲突，与 SFT 及全部留出集保持零文档/零上下文/零问题重叠）。每条保存父样本 ID 和构造方式。训练目标为单行 `Final answer: INSUFFICIENT_EVIDENCE`。有证据与缺证据样本共用提示模板，模型看不到 `answerable` 标签。GRPO 奖励函数对不可回答题采用严格拒答且无编造数字得 `1.0`、未拒答或编造数字得 `0.0`；对可回答数值题采用三级奖励（主验证器命中 `1.0`、非年份/非离散题 1% 量纲兼容近似 `0.7`、错数/量纲错误/误拒答 `0.0`，取消旧版错数 `0.2`/`0.4` 分）。两类拒答均为程序生成的片段级任务。证据不足只针对所给片段，少量自然语言歧义仍可能存在。FinanceBench 的 150 道开放题全部留作评估，SFT 的解释样本取自 TAT-QA 标注且能在原文逐字核对。

**训练入口。** 固定 Qwen tokenizer 过滤超长样本后，4,000 条实际 SFT 候选含 746 FinQA、2,174 常规 TAT-QA、480 解释题、300 拒答和 300 GSM8K。GRPO 按 `answerable` 分层等比例抽样 800 条（720 可答 + 80 拒答；smoke 8 条 = 6 可答 + 2 拒答），同时保留 `grpo_prompt_length=2048` 过滤。预算按时间截止，优化器实际看到的次数以训练日志为准。SFT 的缓存消息、训练时渲染和 GRPO prompt 已逐行核验。[tokenizer_audit.json](experiment/tokenizer_audit.json)

**隔离。** SFT 与 GRPO 的文档 ID、规范化上下文及问题均无交集。金融训练与留出仍按 v2 的公司年度、文档、问题和上下文规则隔离。TAT-QA 缺少可核验公司年度，仅用 UID 和原文匹配。拒答父文档来自金融训练分区。抽取 GSM8K 推理样本时排除整个官方测试集中的同题。CPT 允许共享训练侧财报。无法排除语义近重复或基座预训练接触公开基准。

**评测。** v2 的金融验证、金融测试、通用测试、不可回答测试、CPT 及检索语料均通过原哈希检查。计数题的题型记录仅用于评分。默认关闭标注单位提示。严格数值匹配、年份和计数精确匹配、多答案逐项 F1、开放文本词元 F1 构成主指标。GSM8K 与 FinQA 的末行辅助数值指标容许 1% 舍入误差。拒答记录严格格式、语义拒答和最终结论中的可疑数值，数字标记是启发式代理，人工复核表保留原文。FinanceBench 开放题的词元匹配受措辞影响。检索默认给定文档 ID，可启用同公司候选池。本版检索器为 BM25。[verification.json](experiment/verification.json)
