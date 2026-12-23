# 来源、许可与下载清单

| 数据源 | 官方来源 | 本地版本/状态 | 许可或使用边界 |
|---|---|---|---|
| FinQA | <https://github.com/czyssrs/FinQA> | `0f16e2867befa6840783e58be38c9efb9229d742` | 仓库 `LICENSE` 为 MIT |
| TAT-QA | <https://github.com/NExTplusplus/TAT-QA> | `870accc41953dcde885aabeb963d94aabdc0fbc3` | 仓库 `LICENSE` 为 MIT |
| FinanceBench | <https://github.com/patronus-ai/financebench> | `cc39aeb4afdf33909ee1412188bf89035950c2eb`；150 条开放样本 + 368 PDF | 克隆仓库没有独立 `LICENSE` 文件；公开资料常标为非商业许可，但本项目不据此替上游作法律结论。正式训练/发布前需复核；当前仅作评估 |
| GSM8K | <https://github.com/openai/grade-school-math> | `3101c7d5072418e28b9008a6636bde82a006892c` | 仓库 `LICENSE` 为 MIT |
| MMLU | <https://github.com/hendrycks/test> 与官方 `data.tar` | 代码 `4450500f923c49f1fb1dd3d99108a0bd9717b660`；数据包已下载 | 仓库 `LICENSE` 为 MIT；仍需留意个别题目的上游来源义务 |
| SEC EDGAR | <https://www.sec.gov/search-filings/edgar-application-programming-interfaces> | 未下载 | 必须使用真实可联系的 User-Agent；当前官方最大速率 10 req/s，本项目默认 5、封顶 9；发行人文档再分发权另行复核 |

FinanceBench 完整 10,231 条不是仓库公开下载内容，未伪造、未补齐。SEC 未下载的原因是当前没有用户提供的真实联系邮箱，脚本会拒绝占位邮箱。`download_manifest.json`、`raw_inventory.json` 和 `stats/validation_report.json` 分别记录下载状态、核心文件校验和处理后质量结果。
