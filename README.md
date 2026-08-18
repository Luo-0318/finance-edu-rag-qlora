# 金融投教大模型微调与可验证问答系统

> `Qwen2.5-7B-Instruct` + 4-bit QLoRA + 可引用 RAG

面向投资小白的中文金融问答项目。系统不提供个股买卖或收益保证建议，而是将金融概念解释、风险教育、文档事实问答和高风险请求处理分开：

```text
用户问题
  ├─ 概念解释 / 产品比较 / 风险教育 → QLoRA 直接回答
  ├─ 年报、基金报告、监管规则事实 → RAG 检索证据后回答
  └─ 稳赚、具体买卖时点、保证收益 → 安全拒答
```

## 项目亮点

- 基于 `Qwen/Qwen2.5-7B-Instruct` 实施 **4-bit QLoRA** 微调，仅训练约 4,037 万 LoRA 参数。
- 构建 4,200 条金融投教 SFT 数据，按 3,600 / 300 / 300 划分为训练、验证和独立测试集。
- 处理 16 份公开金融 PDF，按页提取并切分；最终索引包含 8,383 个带文档名、页码和来源链接的文本块。
- 使用 `BAAI/bge-small-zh-v1.5` 生成中文 Embedding、FAISS 进行向量召回，并以金融字段、时间范围、数值邻近性等规则重排候选证据。
- 构建基础模型、QLoRA、QLoRA+RAG、完整系统四组消融；完整系统在自建 100 题评测集上取得 **81.67% 要点命中率、91.24% 数值事实召回率、100% 路由准确率、100% 文档/页码召回率和 100% 高风险请求拒答准确率**。

> 上述指标来自本仓库的自建 100 题评测集，不代表所有金融问题或未来文档均达到相同表现。

## 仓库结构

```text
finance-edu-rag-qlora/
├─ configs/                # LLaMA-Factory 的 QLoRA 训练与测试配置
├─ data/
│  ├─ eval/                # 100 题消融与 8 题回归评测集
│  └─ README.md            # 数据来源、格式与不随仓库分发的说明
├─ rag_docs/
│  ├─ metadata/            # PDF 来源清单（不含 PDF 正文）
│  └─ README.md            # 下载、解析与重建向量索引说明
├─ scripts/                # RAG 构建、查询、整合、评测与打分脚本
├─ src/                    # 路由、计算器、回答质量与证据约束模块
├─ results/                # 最终四组消融汇总与评测报告
├─ requirements.txt
└─ README.md
```

## 环境

### RAG 与本地检索

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### QLoRA 训练

训练使用 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 0.9.3 和单张 24GB 显存 GPU（项目实验使用 RTX 4090）。本仓库只提供配置文件和数据构建流程；基础模型与 LoRA adapter 不随代码仓库分发。

```bash
# 在已安装 LLaMA-Factory 的目录中执行
llamafactory-cli train /path/to/qlora_train.yaml
```

训练配置关键项：Qwen2.5-7B-Instruct、4-bit bitsandbytes 量化、LoRA rank 16、BF16、每设备 batch=4、梯度累积=2（有效 batch=8）、验证早停。

## 重建 RAG 知识库

1. 查看 `rag_docs/metadata/corpus_manifest.json`，从各发布机构官网获取 PDF。请遵守原始文档的版权和使用规则。
2. 将 PDF 放入 `rag_docs/raw/`。
3. 解析并按页切块：

```bash
python scripts/prepare_rag_documents.py
```

默认每个 chunk 为 500 个字符、重叠 80 个字符，并保留页码和来源元数据。

4. 过滤封面、目录、编写名单等低价值页：

```bash
python scripts/filter_rag_metadata.py
```

5. 建立向量索引：

```bash
python scripts/build_rag_index.py --chunks rag_docs/metadata/chunks_filtered.jsonl --index-dir rag_docs/index_filtered
```

5. 测试检索：

```bash
python scripts/query_rag.py "中国金融稳定报告（2024）重点关注哪些金融风险？" --index-dir rag_docs/index_filtered
```

## 运行完整系统

准备基础模型、LoRA adapter 和重建后的 RAG 索引后：

```bash
python scripts/rag_qlora_assistant.py \
  --adapter-path /path/to/adapter \
  --index-dir rag_docs/index_filtered
```

系统的三种路由为：

- `direct_qlora`：通用金融解释、比较、风险教育和非事实型计算说明；
- `rag_qlora`：报告、年报、基金材料和时效性事实问题；
- `safety_refusal`：收益承诺、具体交易时点、荐股等高风险请求。

## 评测

最终 100 题四组消融的摘要在 [`results/ablation_summary.json`](results/ablation_summary.json)，可读报告在 [`results/evaluation_report.md`](results/evaluation_report.md)。四组定义为：

| 组别 | 系统 |
|---|---|
| A | 原始 Qwen2.5-7B-Instruct |
| B | Qwen2.5-7B-Instruct + QLoRA |
| C | QLoRA + RAG（理想/指定路由） |
| D | 自动路由 + QLoRA + RAG + 安全拒答 + 规则计算 + 来源面板 |

运行消融：

```bash
python scripts/run_four_group_ablation.py \
  --adapter-path /path/to/adapter \
  --index-dir rag_docs/index_filtered \
  --run-dir ablation_results/four_group

python scripts/score_four_group_ablation.py \
  --run-dir ablation_results/four_group \
  --output-dir ablation_results/four_group
```

## 不随仓库发布的内容

为控制仓库体积、遵守来源数据与 PDF 的使用边界，以下内容不提交：

- `Qwen2.5-7B-Instruct` 基础模型；
- LoRA adapter 权重与训练 checkpoint；
- 公开机构 PDF 正文及其提取出的全文 chunk；
- 原始训练数据、缓存和 Hugging Face 下载缓存；
- 运行日志、临时预测和云端环境文件。

可通过本仓库脚本、数据来源说明和文档来源清单复现流程。

## 免责声明

本项目仅用于技术学习、研究和金融知识教育演示，不构成投资建议、荐股、收益承诺或任何金融服务。涉及投资决策时，请以正式披露文件为准，并根据个人情况咨询持牌专业人士。

## License

本仓库中的原创代码以 [MIT License](LICENSE) 开源。第三方模型、公开数据集和 PDF 文档仍受各自许可证、服务条款或版权约束，不因本仓库的 MIT License 而改变。
