# 数据说明

## 训练数据

最终 SFT 数据共 4,200 条，按 3,600 / 300 / 300 划分为训练、验证和独立测试集。数据构建流程包括公开中文金融数据的检查、筛选、去重、风险过滤、任务重标注与格式规范化。

上游来源包括：

- `BAAI/IndustryInstruction_Finance-Economics`
- `Hello-SimpleAI/HC3-Chinese` 的 finance 子集

本开源仓库不直接分发原始或处理后的训练数据。原因是上游数据分别具有自己的许可证/使用条款，且最终数据包含项目级处理结果。请在使用前自行阅读和遵守上游许可证，并通过本仓库的数据处理脚本复现。

## 评测数据

`data/eval/` 包含：

- `finance_edu_ablation_eval_v1_100.jsonl`：100 题四组消融评测集；
- `finance_edu_final_regression_8.jsonl`：8 题针对性回归集。

这些评测题用于项目内部能力比较，覆盖概念解释、产品比较、风险教育、计算、文档事实、混合场景和高风险请求。评测指标及限制见 `results/evaluation_report.md`。
