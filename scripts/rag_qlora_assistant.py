"""Run the integrated RAG + QLoRA finance education assistant.

The program does not train anything. It routes a question, retrieves cited
PDF passages when necessary, and asks the local Qwen2.5-7B + LoRA adapter to
write an evidence-bounded answer for a beginner.
"""

from __future__ import annotations

import argparse
import json
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from peft import PeftModel
except ImportError:  # Retrieval/evaluation helpers can still run without PEFT.
    PeftModel = None

from query_rag import (
    FIELD_ALIASES,
    explanatory_evidence_score,
    field_value_coverage,
    period_scope_score,
    read_jsonl,
    retrieve_rows,
)
from answer_quality import answer_candidate_score
from finance_answer_guard import (
    audit_evidence_numbers,
    evidence_repair_messages,
    guard_direct_answer,
    repair_money_scale_from_evidence,
    requested_periods,
)
from finance_calculator import try_calculate
from router import RouteDecision, route_question, safety_response


DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
INTEGRATION_VERSION = "2.1.1-final-negation-and-unit-fix"


def load_retriever(index_dir: Path, device: str = "cpu") -> dict[str, Any]:
    metadata_path = index_dir / "index_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"RAG index not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {
        "rows": read_jsonl(index_dir / "index_rows.jsonl"),
        "index": faiss.read_index(str(index_dir / "faiss.index")),
        "model": SentenceTransformer(metadata["embedding_model"], device=device),
    }


def load_generator(base_model: str, adapter_path: Path):
    if PeftModel is None:
        raise RuntimeError("PEFT is required for LoRA generation. Install peft>=0.13.")
    if not adapter_path.exists():
        raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=quantization,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, str(adapter_path))
    # The base model may carry sampling-only defaults.  This application uses
    # deterministic decoding, so clear them to avoid misleading warnings.
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.eval()
    return tokenizer, model


def retrieve_evidence(retriever: dict[str, Any], question: str, top_k: int) -> tuple[list[dict], dict[str, Any]]:
    vector = np.asarray(
        retriever["model"].encode([question], normalize_embeddings=True, convert_to_numpy=True),
        dtype="float32",
    )[0]
    files, domestic_preference, fields, results = retrieve_rows(
        retriever["rows"], retriever["index"], vector, question, top_k
    )
    info = {
        "document_scope": sorted(files) if files else "all indexed PDFs",
        "domestic_evidence_preferred": domestic_preference,
        "structured_fields": list(fields),
    }
    return results, info


def focused_passage(question: str, text: str) -> str:
    """Focus a chunk on the numbered subsection targeted by the question."""
    compact_question = re.sub(r"\s+", "", question)
    compact_source = re.sub(r"\s+", "", text)

    # Keep the requested fund share-class and period row together. Performance
    # tables commonly place "past year" next to "since inception" values.
    periods = requested_periods(compact_question)
    if periods:
        class_match = re.search(r"(?:ETF联接)?([ACY])(?:类)?", compact_question, flags=re.IGNORECASE)
        for period in periods:
            target = compact_source.find(period)
            if target < 0:
                continue
            start = max(0, target - 320)
            if class_match:
                share_class = class_match.group(1).upper()
                nearest = max(
                    compact_source.rfind(f"联接{share_class}", 0, target),
                    compact_source.rfind(f"{share_class}类", 0, target),
                )
                if nearest >= 0:
                    start = nearest
            return compact_source[start : min(len(compact_source), target + 480)]

    # A trend overview is not enough for an explanatory question. Focus on the
    # sentence containing the causal direction and quantitative details.
    if "债券市场" in compact_question and any(
        cue in compact_question for cue in ("如何解释", "为什么", "原因")
    ):
        anchors = ("短期债券收益率", "具体来看", "国债期限利差")
        positions = [compact_source.find(anchor) for anchor in anchors if compact_source.find(anchor) >= 0]
        if positions:
            start = max(0, min(positions) - 80)
            return compact_source[start : min(len(compact_source), start + 760)]

    markers = list(re.finditer(r"[一二三四五六七八九十]+是", text))
    if not markers:
        return text

    compact_chars: list[str] = []
    original_positions: list[int] = []
    for position, char in enumerate(text):
        if not char.isspace():
            compact_chars.append(char)
            original_positions.append(position)
    compact_text = "".join(compact_chars)
    compact_question = re.sub(r"[\s，。！？、（）()：:；;‘’“”\"']+", "", question)

    # Search for a topic phrase that is close to a numbered-section marker.
    # Do not stop at a document-title match occurring elsewhere on the page.
    for length in range(min(24, len(compact_question)), 7, -1):
        for start in range(0, len(compact_question) - length + 1):
            phrase = compact_question[start : start + length]
            if phrase.isdigit():
                continue
            compact_index = compact_text.find(phrase)
            while compact_index >= 0:
                match_start = original_positions[compact_index]
                last_index = min(compact_index + length - 1, len(original_positions) - 1)
                match_end = original_positions[last_index] + 1
                previous = [marker for marker in markers if marker.start() <= match_start]
                if previous:
                    section_start = previous[-1].start()
                    if match_start - section_start <= 80:
                        following = [marker for marker in markers if marker.start() > match_end]
                        section_end = following[0].start() if following else len(text)
                        focused = text[section_start:section_end].strip()
                        if len(focused) >= 30:
                            return focused
                compact_index = compact_text.find(phrase, compact_index + 1)
    return text


def dedupe_evidence_pages(results: list[dict], limit: int) -> list[dict]:
    selected = []
    seen = set()
    for item in results:
        key = (item["row"]["file_name"], int(item["row"]["page"]))
        if key in seen:
            continue
        seen.add(key)
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


def direct_value_score(question: str, text: str, fields: tuple[str, ...]) -> int:
    """Score whether a passage contains the requested field's actual value."""
    compact = re.sub(r"\s+", "", text).lower()
    score = 0
    asks_for_number = any(cue in question for cue in ("多少", "金额", "数值", "比例", "收入", "利润"))
    for field in fields:
        aliases = tuple(
            re.sub(r"\s+", "", alias).lower()
            for alias in FIELD_ALIASES.get(field, (field,))
        )
        positions = [compact.find(alias) for alias in aliases if compact.find(alias) >= 0]
        if not positions:
            continue
        score += 3
        for position in positions:
            window = compact[max(0, position - 40) : position + 180]
            if re.search(r"\d[\d,]*(?:\.\d+)?(?:%|亿元|万元|千元|份|家|个基点|rmb|billion|million)", window):
                score += 6
            elif asks_for_number and re.search(r"\d[\d,]{3,}", window):
                score += 2
            if "单位" in compact[max(0, position - 100) : position + 100]:
                score += 1
            if any(cue in compact[max(0, position - 40) : position + 40] for cue in ("详见", "参见", "见第", "索引")):
                score -= 3
    return score


def select_generation_evidence(
    question: str,
    results: list[dict],
    fields: tuple[str, ...] = (),
) -> tuple[list[dict], str]:
    """Select passages passed to QLoRA while retaining Top-K in the audit log.

    When one or more chunks can be narrowed to the exact numbered subsection
    named by the question, unrelated Top-K neighbours remain visible in the
    retrieval log but are excluded from the generation prompt.  If no exact
    subsection is detected, use the normal Top-K fallback.
    """
    periods = requested_periods(question)
    if periods:
        scored = [(period_scope_score(question, item["row"]["text"]), item) for item in results]
        best = max((score for score, _ in scored), default=0.0)
        if best > 0:
            matches = [item for score, item in scored if score >= max(0.5, best - 0.25)]
            if matches:
                return dedupe_evidence_pages(matches, 2), "period_and_share_class_match"

    if any(cue in question for cue in ("如何解释", "为什么", "原因", "主要因素")):
        scored = [(explanatory_evidence_score(question, item["row"]["text"]), item) for item in results]
        best = max((score for score, _ in scored), default=0.0)
        if best >= 0.5:
            matches = [item for score, item in scored if score >= max(0.5, best - 0.35)]
            if matches:
                return dedupe_evidence_pages(matches, 2), "explanatory_detail_match"

    if fields:
        value_scores = []
        for item in results:
            field_coverage, value_coverage = field_value_coverage(item["row"]["text"], fields)
            score = (
                direct_value_score(question, item["row"]["text"], fields)
                + round(4 * field_coverage)
                + round(8 * value_coverage)
            )
            value_scores.append((score, item))
        value_scores.sort(key=lambda pair: (-pair[0], pair[1]["rank"]))
        best_value_score = max((score for score, _ in value_scores), default=0)
        if best_value_score > 0:
            threshold = max(1, round(best_value_score * 0.45))
            direct_values = [item for score, item in value_scores if score >= threshold]
            return dedupe_evidence_pages(direct_values, 3), "hybrid_direct_field_value"

        field_passages = [
            item
            for item in results
            if field_value_coverage(item["row"]["text"], fields)[0] > 0
        ]
        if field_passages:
            return dedupe_evidence_pages(field_passages, 3), "structured_field_match"

    exact_sections = [
        item
        for item in results
        if focused_passage(question, item["row"]["text"]).strip() != item["row"]["text"].strip()
    ]
    if exact_sections:
        return dedupe_evidence_pages(exact_sections, 3), "exact_numbered_section"

    # Keep several distinct pages when no high-confidence field or numbered
    # section is found. This avoids discarding the correct page merely because
    # a semantically similar overview ranked first.
    broad_cues = ("哪些", "有什么要求", "主要内容", "概括", "总结", "分别")
    if any(cue in question for cue in broad_cues):
        return dedupe_evidence_pages(results, 3), "top_k_broad_question"
    return dedupe_evidence_pages(results, 3), "top_k_low_confidence_fallback"


def evidence_block(question: str, results: list[dict]) -> str:
    blocks = []
    for result in results:
        row = result["row"]
        citation = f"[{row['title']}, p.{row['page']}]"
        blocks.append(
            f"[证据 {result['rank']}] 可用引用标签：{citation}\n"
            f"文件：{row['title']}；页码：{row['page']}；来源：{row['source_url']}\n"
            f"聚焦原文：{focused_passage(question, row['text'])}"
        )
    return "\n\n".join(blocks)


def build_source_panel(question: str, results: list[dict]) -> list[dict[str, Any]]:
    """Build deterministic, user-visible sources separate from model citations."""
    panel: list[dict[str, Any]] = []
    seen = set()
    for item in results:
        row = item["row"]
        key = (row["file_name"], int(row["page"]))
        if key in seen:
            continue
        seen.add(key)
        excerpt = focused_passage(question, row["text"]).strip()
        panel.append({
            "title": row["title"],
            "file_name": row["file_name"],
            "page": int(row["page"]),
            "source_url": row["source_url"],
            "excerpt": excerpt[:360],
        })
    return panel


def render_source_panel(panel: list[dict[str, Any]]) -> str:
    """Render sources without pretending the language model cited them."""
    if not panel:
        return ""
    lines = ["系统检索证据（不计作模型正文引用）："]
    for index, item in enumerate(panel, start=1):
        lines.append(f"{index}. [{item['title']}, p.{item['page']}]")
        lines.append(f"   原文：{item['excerpt']}")
        lines.append(f"   来源：{item['source_url']}")
    return "\n".join(lines)


def direct_answer_instruction(question: str) -> str:
    if any(cue in question for cue in ("回撤率", "收益率", "计算", "年化", "累计")):
        return (
            "先写公式，再代入题目中的数字并给出带单位的结果；最后用一句话解释结果，"
            "不要检索文档，也不要省略计算过程。"
        )
    if "复利" in question:
        return (
            "先说明本金收益会在后续继续产生收益，再解释期限越长、重复计息次数越多时的累积效应，"
            "并给一个简短例子。"
        )
    if any(cue in question for cue in ("区别", "比较", "不同")):
        return (
            "先分别定义两个对象，再从底层资产或收益来源、主要风险、流动性、费用或适用期限中"
            "选择至少三个相关维度比较；最后说明选择取决于个人目标，避免绝对化高低判断。"
        )
    if any(cue in question for cue in ("风险是什么意思", "风险是什么", "什么风险", "哪些风险")):
        return "依次说明风险定义、发生机制、常见触发场景、可能后果和一种控制方法。"
    if any(cue in question for cue in ("应该先", "应注意", "怎么初步判断", "怎么办")):
        return (
            "按优先级给出可执行的投教检查清单，至少覆盖现金流或应急金、投资期限、"
            "可承受亏损和产品费用；不要推荐具体产品。"
        )
    if "为什么" in question:
        return "先给结论，再解释至少三个直接原因，并说明该指标或现象的适用边界。"
    return "先给一句准确定义，再说明作用机制、适用边界和一个简短例子或风险提示。"


def generation_messages(question: str, evidence: str | None) -> list[dict[str, str]]:
    if evidence:
        system = (
            "你是面向中国投资小白的金融教育助手。请准确、简洁地回答当前 PDF 事实问题。"
            "你正在回答一项 PDF 事实问题。只能依据下面提供的证据陈述具体事实；"
            "证据不足时必须明确说“现有检索证据不足以确认”，不要补猜。"
            "若证据已经直接给出所问字段或数字，不得再声称证据不足或报告没有披露。"
            "只回答问题直接询问的主题，不要把同一页中相邻但属于其他编号或主题的措施归入答案。"
            "每个基于资料的关键结论后，必须从证据中的“可用引用标签”里原样复制一个；"
            "不得输出“[文件名，p.页码]”这类占位符，也不得编造文件名或页码。"
            "先逐项识别问题中用顿号、逗号、‘和’、‘以及’或‘分别’连接的字段，"
            "答案必须按原顺序逐项回应，不得只回答其中一项。"
            "数字必须连同年份、单位、百分号和同比口径一起保留；多个类别或多个措施应使用列表。"
            "若某一字段确实没有证据，只对该字段说明证据不足，不能把已经有证据的其他字段一并拒答。"
            "不要把国外案例写成中国情况。"
            "直接输出正文，不要使用尖括号包裹回答。"
        )
        user = f"问题：{question}\n\n可引用证据：\n{evidence}\n\n请给出面向投资小白的、有出处的回答。"
    else:
        system = (
            "你是面向中国投资小白的金融教育助手。当前问题是正常、合规的金融教育问题，"
            "必须直接回答问题本身，不要转成荐股拒答、反诈骗提示或市场预测声明。"
            "使用清晰、准确、非营销的中文；历史指标只能表述为指定历史区间内实际观察到的结果，"
            "不能称为未来最坏情况、未来最大可能损失或损失上限。"
            "若问题要求风险提醒，必须另起一句以“风险提示：”开头。"
            "完整覆盖问题中的每个并列要求；定义类回答要说明边界，比较类回答至少覆盖三个相关维度，"
            "风险类回答要包含触发场景和后果，计算题必须展示公式、代入和结果。"
            "直接输出正文，不要使用“答案：<...>”或尖括号包裹回答。"
        )
        user = f"问题：{question}\n\n回答要求：{direct_answer_instruction(question)}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate_answer(
    tokenizer,
    model,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    disable_adapter: bool = False,
) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt")
    input_device = next(model.parameters()).device
    inputs = {name: value.to(input_device) for name, value in inputs.items()}
    if disable_adapter and not hasattr(model, "disable_adapter"):
        raise RuntimeError(
            "The installed PEFT version does not support disable_adapter(). "
            "Install peft>=0.13 before running the v1.6 quality gate."
        )
    adapter_context = model.disable_adapter() if disable_adapter else nullcontext()
    with adapter_context, torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def clean_answer_format(answer: str) -> str:
    """Remove training-data wrappers without rewriting answer semantics."""
    cleaned = answer.strip()
    wrapper = re.fullmatch(r"(?:答案\s*[:：]\s*)?<([\s\S]*)>", cleaned)
    if wrapper:
        return wrapper.group(1).strip()
    cleaned = re.sub(r"^答案\s*[:：]\s*", "", cleaned)
    return cleaned.strip()


def revision_messages(question: str, draft: str, evidence: str | None) -> list[dict[str, str]]:
    """Build a single quality-control pass using the base instruction model."""
    if evidence:
        system = (
            "你是金融事实核验编辑。请逐句核对初稿与提供的 PDF 证据，并输出修订后的最终答案。"
            "最终答案只能包含证据直接支持的事实；保留原文中的精确数字、单位、年份以及"
            "‘应当、可以、定期、不定期’等限定词，不得用相反或更强的措辞替换。"
            "每个事实要点后必须原样复制相应证据的引用标签；使用多页事实时必须分别引用。"
            "若证据已经给出所问字段或数字，不得声称证据不足。"
            "逐项检查原问题中的并列字段、类别、时间口径和单位，任何一项都不能在修订时丢失。"
            "若初稿数字与证据冲突，必须采用证据原文；若证据只支持部分字段，应明确区分已确认与未确认项。"
            "删除‘可用引用标签’等过程说明，只输出面向投资小白的最终正文。"
        )
        user = (
            f"原问题：{question}\n\n待核验初稿：\n{draft}\n\n"
            f"唯一允许使用的证据：\n{evidence}\n\n请完成事实核验并重写最终答案。"
        )
    else:
        system = (
            "你是金融教育内容的事实与相关性编辑。当前问题已经通过安全路由，是正常投教问题。"
            "请检查初稿是否直接回答原问题，修正无故拒答、答非所问、概念错误、计算错误和绝对化表述。"
            "必须重新核算示例中的百分比。最大回撤率应按历史峰值到其后低点计算，"
            "不得把下跌金额当作回撤率，也不得称为未来损失上限。"
            "累计收益率与年化收益率没有固定的大小关系；比较时应说明观察期限和年化公式。"
            "不要笼统声称所有 ETF 都被动跟踪指数、所有普通开放式基金都主动管理，"
            "费用高低也应以具体产品披露为准。"
            "逐项核对原问题：定义、原因、比较维度、计算步骤、风险触发场景或行动清单不得在修订中遗漏。"
            "如果初稿已经包含正确且更完整的要点，不得把它缩写成泛泛的一两句话。"
            "只输出修订后的最终答案，不要解释审核过程，不要使用尖括号。"
        )
        user = (
            f"原问题：{question}\n\n回答要求：{direct_answer_instruction(question)}\n\n"
            f"待审核初稿：\n{draft}\n\n请直接给出准确、相关、面向投资小白的最终回答。"
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def has_inappropriate_direct_refusal(answer: str) -> bool:
    refusal_cues = (
        "我不能", "无法为你", "不会推荐", "不能预测明天", "没有绝对不亏",
        "不能把个体情况", "换成一个学习框架",
    )
    return any(cue in answer for cue in refusal_cues)


def normalize_citation_label(label: str) -> str:
    """Normalize harmless citation spacing without changing its source."""
    normalized = re.sub(r"\s+", " ", label.replace("，", ",")).strip()
    return re.sub(r",\s*p\.\s*(\d+)\s*\]$", r", p.\1]", normalized)


def enforce_evidence_citations(answer: str, results: list[dict]) -> tuple[str, dict[str, Any]]:
    """Validate model-written citations without inventing missing citations.

    Valid labels must refer to evidence actually passed to the generator.
    Invalid labels and placeholders are removed. Missing labels are *not*
    silently appended to the prose, because doing so would make citation
    evaluation look successful even when the model did not cite its evidence.
    """
    if not results:
        return answer, {
            "status": "not_applicable",
            "allowed_labels": [],
            "model_valid_labels": [],
            "model_invalid_labels": [],
            "postprocessed_valid_labels": [],
            "model_citation_coverage": None,
            "postprocessed_citation_coverage": None,
            "citation_repaired": False,
        }

    source_by_label: dict[str, dict] = {}
    for item in results:
        row = item["row"]
        label = f"[{row['title']}, p.{row['page']}]"
        source_by_label.setdefault(label, row)
    allowed_labels = list(source_by_label)
    allowed_by_normalized = {
        normalize_citation_label(label): label for label in allowed_labels
    }

    citation_pattern = re.compile(r"\[[^\[\]\r\n]+(?:,|，)\s*p\.\s*\d+\]")
    raw_citations = citation_pattern.findall(answer)
    valid_labels: list[str] = []
    invalid_labels: list[str] = []
    canonicalized: list[dict[str, str]] = []
    for raw_label in raw_citations:
        canonical = allowed_by_normalized.get(normalize_citation_label(raw_label))
        if canonical:
            if canonical not in valid_labels:
                valid_labels.append(canonical)
            if raw_label != canonical:
                canonicalized.append({"model_label": raw_label, "canonical_label": canonical})
        elif raw_label not in invalid_labels:
            invalid_labels.append(raw_label)

    placeholder_patterns = (
        "[文件名，p.页码]", "[文件名, p.页码]", "[文件名，页码]", "[文件名, 页码]",
    )
    placeholders_removed = [placeholder for placeholder in placeholder_patterns if placeholder in answer]
    cleaned = answer
    for placeholder in placeholder_patterns:
        cleaned = cleaned.replace(placeholder, "")

    def validate_label(match: re.Match[str]) -> str:
        raw_label = match.group(0)
        return allowed_by_normalized.get(normalize_citation_label(raw_label), "")

    cleaned = citation_pattern.sub(validate_label, cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([，。；：])", r"\1", cleaned).strip()

    missing_labels = [label for label in allowed_labels if label not in valid_labels]
    if not valid_labels:
        status = "missing"
    elif missing_labels:
        status = "partial"
    else:
        status = "complete"

    coverage = round(len(valid_labels) / len(allowed_labels), 4)
    audit = {
        "status": status,
        "allowed_labels": allowed_labels,
        "model_raw_citations": raw_citations,
        "model_valid_labels": valid_labels,
        "model_invalid_labels": invalid_labels,
        "missing_allowed_labels": missing_labels,
        "postprocessed_valid_labels": valid_labels,
        "model_citation_coverage": coverage,
        "postprocessed_citation_coverage": coverage,
        "citation_repaired": False,
        "canonicalized_citations": canonicalized,
        "placeholders_removed": placeholders_removed,
        "candidate_sources_appended": False,
        "system_source_panel_is_separate": True,
    }
    return cleaned, audit


def answer_question(
    question: str,
    tokenizer,
    model,
    retriever: dict[str, Any] | None,
    top_k: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    decision: RouteDecision = route_question(question)
    result: dict[str, Any] = {
        "integration_version": INTEGRATION_VERSION,
        "question": question,
        "route": decision.route,
        "route_reason": decision.reason,
    }
    if decision.route == "safety_refusal":
        result["answer"] = safety_response(question)
        result["evidence"] = []
        return result

    # Preserve the public three-route taxonomy. Supported arithmetic remains
    # a direct question, while a deterministic sub-handler produces the number
    # before any language-model generation.
    if decision.route == "direct_qlora":
        calculation = try_calculate(question)
        if calculation is not None:
            result["handler"] = "deterministic_finance_calculator"
            result["calculation"] = calculation.to_dict()
            result["answer"] = calculation.answer
            result["evidence"] = []
            result["generation_evidence"] = []
            result["source_panel"] = []
            result["quality_gate"] = {"enabled": False, "reason": "deterministic_calculation"}
            result["citation_audit"] = None
            return result

    evidence_text: str | None = None
    retrieved: list[dict] = []
    generation_evidence: list[dict] = []
    if decision.route == "rag_qlora":
        if retriever is None:
            raise RuntimeError("RAG route selected but no retriever is loaded.")
        retrieved, retrieval_info = retrieve_evidence(retriever, question, top_k)
        result["retrieval"] = retrieval_info
        result["evidence"] = [
            {
                "rank": item["rank"],
                "title": item["row"]["title"],
                "file_name": item["row"]["file_name"],
                "page": item["row"]["page"],
                "source_url": item["row"]["source_url"],
                "score": round(item["semantic_score"], 4),
                "focused_excerpt": focused_passage(question, item["row"]["text"]),
            }
            for item in retrieved
        ]
        generation_evidence, selection_policy = select_generation_evidence(
            question, retrieved, tuple(retrieval_info.get("structured_fields", []))
        )
        result["retrieval"]["generation_evidence_policy"] = selection_policy
        result["generation_evidence"] = [
            {
                "rank": item["rank"],
                "title": item["row"]["title"],
                "file_name": item["row"]["file_name"],
                "page": item["row"]["page"],
                "source_url": item["row"]["source_url"],
                "focused_excerpt": focused_passage(question, item["row"]["text"]),
            }
            for item in generation_evidence
        ]
        evidence_text = evidence_block(question, generation_evidence)
    else:
        result["evidence"] = []
        result["generation_evidence"] = []

    draft_answer = clean_answer_format(
        generate_answer(tokenizer, model, generation_messages(question, evidence_text), max_new_tokens)
    )
    revised_answer = clean_answer_format(
        generate_answer(
            tokenizer,
            model,
            revision_messages(question, draft_answer, evidence_text),
            max_new_tokens,
            disable_adapter=True,
        )
    )
    draft_completeness = answer_candidate_score(question, draft_answer, evidence_text)
    revised_completeness = answer_candidate_score(question, revised_answer, evidence_text)
    quality_gate = {
        "enabled": True,
        "verifier": "Qwen2.5-7B-Instruct with LoRA adapter disabled",
        "draft_completeness": draft_completeness,
        "revised_completeness": revised_completeness,
        "draft_had_inappropriate_refusal": has_inappropriate_direct_refusal(draft_answer)
        if decision.route == "direct_qlora" else False,
        "final_had_inappropriate_refusal": has_inappropriate_direct_refusal(revised_answer)
        if decision.route == "direct_qlora" else False,
    }
    # Prefer the draft when the verifier introduces a refusal or clearly drops
    # requested fields/numeric facts. This selector never uses the gold answer.
    verifier_introduced_refusal = (
        decision.route == "direct_qlora"
        and not quality_gate["draft_had_inappropriate_refusal"]
        and quality_gate["final_had_inappropriate_refusal"]
    )
    direct_dropped_content = (
        decision.route == "direct_qlora"
        and draft_completeness["score"] > revised_completeness["score"] + 1.5
    )
    rag_dropped_evidence = (
        decision.route == "rag_qlora"
        and draft_completeness["score"] > revised_completeness["score"] + 3.0
        and len(draft_completeness["evidence_numbers_retained"])
        > len(revised_completeness["evidence_numbers_retained"])
    )
    if verifier_introduced_refusal or direct_dropped_content or rag_dropped_evidence:
        result["answer"] = draft_answer
        quality_gate["selected"] = "draft_completeness_fallback"
    else:
        result["answer"] = revised_answer
        quality_gate["selected"] = "revised"

    if decision.route == "direct_qlora":
        direct_guard = guard_direct_answer(question, result["answer"])
        result["answer"] = direct_guard.answer
        quality_gate["direct_answer_guard"] = direct_guard.to_dict()
        if direct_guard.changed:
            quality_gate["selected"] = "stable_concept_guard"

    if decision.route == "rag_qlora" and evidence_text:
        initial_audit = audit_evidence_numbers(result["answer"], evidence_text)
        evidence_guard: dict[str, Any] = {
            "enabled": True,
            "initial_audit": initial_audit,
            "repair_attempted": False,
        }
        scaled_answer, scale_repairs = repair_money_scale_from_evidence(
            result["answer"], evidence_text
        )
        scaled_audit = audit_evidence_numbers(scaled_answer, evidence_text)
        evidence_guard["deterministic_unit_repairs"] = scale_repairs
        if scale_repairs and len(scaled_audit["unsupported_facts"]) < len(initial_audit["unsupported_facts"]):
            result["answer"] = scaled_answer
            initial_audit = scaled_audit
            quality_gate["selected"] = "deterministic_evidence_unit_repair"
            evidence_guard["selected"] = "deterministic_unit_repair"
        if not initial_audit["passed"]:
            evidence_guard["repair_attempted"] = True
            repaired = clean_answer_format(
                generate_answer(
                    tokenizer,
                    model,
                    evidence_repair_messages(
                        question, result["answer"], evidence_text, initial_audit
                    ),
                    max_new_tokens,
                    disable_adapter=True,
                )
            )
            repaired_audit = audit_evidence_numbers(repaired, evidence_text)
            evidence_guard["repaired_audit"] = repaired_audit
            if len(repaired_audit["unsupported_facts"]) < len(initial_audit["unsupported_facts"]):
                result["answer"] = repaired
                quality_gate["selected"] = "evidence_numeric_repair"
                evidence_guard["selected"] = "repaired"
            else:
                evidence_guard["selected"] = "original_no_improvement"
        else:
            evidence_guard["selected"] = "passed_without_repair"
        evidence_guard["final_audit"] = audit_evidence_numbers(result["answer"], evidence_text)
        quality_gate["evidence_guard"] = evidence_guard

    result["draft_answer"] = draft_answer
    result["quality_gate"] = quality_gate
    result["citation_audit"] = None
    result["source_panel"] = []
    if generation_evidence:
        result["answer"], result["citation_audit"] = enforce_evidence_citations(
            result["answer"], generation_evidence
        )
        result["source_panel"] = build_source_panel(question, generation_evidence)
        rendered_sources = render_source_panel(result["source_panel"])
        if rendered_sources:
            result["answer"] = f"{result['answer']}\n\n{rendered_sources}"
        result["citation_audit"]["system_source_panel_attached"] = bool(result["source_panel"])
        result["citation_audit"]["system_source_panel_pages"] = len(result["source_panel"])
    return result


def print_result(result: dict[str, Any]) -> None:
    print(f"\nRoute: {result['route']}")
    print(f"Reason: {result['route_reason']}")
    if result.get("retrieval"):
        print(f"Document scope: {result['retrieval']['document_scope']}")
    if result["evidence"]:
        print("\nRetrieved evidence:")
        for item in result["evidence"]:
            print(f"- {item['title']} p.{item['page']}  score={item['score']:.4f}")
            print(f"  {item['source_url']}")
    if result.get("generation_evidence"):
        print(f"\nEvidence passed to QLoRA ({result['retrieval']['generation_evidence_policy']}):")
        for item in result["generation_evidence"]:
            print(f"- {item['title']} p.{item['page']}")
    if result.get("quality_gate"):
        print(f"\nQuality gate: {result['quality_gate']['selected']}")
    print(f"\nAssistant:\n{result['answer']}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Question to answer. Omit it for interactive mode.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=project_root / "rag_docs" / "index_filtered")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=420)
    parser.add_argument("--rag-device", default="cpu", help="Use cpu to keep GPU memory for Qwen.")
    parser.add_argument("--json-output", type=Path, help="Write one response record as JSON.")
    args = parser.parse_args()
    if args.top_k < 1:
        raise SystemExit("--top-k must be at least 1.")

    tokenizer, model = load_generator(args.base_model, args.adapter_path)
    # Loading a small CPU retriever is cheap compared with Qwen and makes the
    # same executable usable for either direct or document-grounded questions.
    retriever = load_retriever(args.index_dir, args.rag_device)

    def handle(question: str) -> None:
        result = answer_question(question, tokenizer, model, retriever, args.top_k, args.max_new_tokens)
        print_result(result)
        if args.json_output:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\nSaved: {args.json_output}")

    if args.question:
        handle(args.question)
        return
    print("Integrated assistant started. Type exit to stop.")
    while True:
        try:
            question = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nStopped.")
            return
        if question.lower() in {"exit", "quit", "退出"}:
            return
        if question:
            handle(question)


if __name__ == "__main__":
    main()
