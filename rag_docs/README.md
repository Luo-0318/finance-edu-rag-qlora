# RAG 文档与索引说明

项目使用 16 份公开金融 PDF 构建本地知识库，包括银行与上市公司年报、基金报告、金融稳定报告及投资者教育/规则材料。

## 为什么不直接上传 PDF 和索引？

- PDF 的版权归原发布机构所有；公开可访问不等于适合二次打包发布。
- 索引中的 chunk 含有大段 PDF 提取文本，也不在本仓库中分发。
- 为了可复现，本仓库提供 `metadata/corpus_manifest.json`：其中记录文档名称、发布机构、年份、原始公开 URL、页数与 SHA256。

## 重建步骤

1. 从 `metadata/corpus_manifest.json` 中的官方 URL 下载 PDF，放入 `rag_docs/raw/`。
2. 执行：

```bash
python scripts/prepare_rag_documents.py
```

默认采用页级文本保留、500 字符 chunk、80 字符重叠。

3. 可选地过滤封面、目录和编写名单等低价值页，然后执行：

```bash
python scripts/build_rag_index.py \
  --chunks rag_docs/metadata/chunks_filtered.jsonl \
  --index-dir rag_docs/index_filtered
```

最终项目使用 `BAAI/bge-small-zh-v1.5` 生成 512 维向量，并使用 L2 归一化向量的内积实现余弦相似度检索。
