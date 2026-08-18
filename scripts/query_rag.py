"""Retrieve cited PDF passages from the local RAG v0 index."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

try:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise SystemExit("Missing RAG dependencies. Run: python -m pip install -r requirements-rag.txt") from exc


# The source manifest uses portable English titles. Unicode escapes preserve
# Chinese aliases even when a Windows terminal has a non-UTF-8 code page.
DOCUMENT_HINTS: dict[str, tuple[str, ...]] = {
    "01_ICBC_2025_annual_report.pdf": ("\u5de5\u5546\u94f6\u884c", "\u4e2d\u56fd\u5de5\u5546\u94f6\u884c", "icbc"),
    "02_ICBC_2024_annual_report.pdf": ("\u5de5\u5546\u94f6\u884c", "\u4e2d\u56fd\u5de5\u5546\u94f6\u884c", "icbc"),
    "03_BOC_2025_annual_report.pdf": ("\u4e2d\u56fd\u94f6\u884c", "bank of china"),
    "04_BOC_2024_financial_statements.pdf": ("\u4e2d\u56fd\u94f6\u884c", "bank of china"),
    "05_CATL_2025_annual_report.pdf": ("\u5b81\u5fb7\u65f6\u4ee3", "catl"),
    "06_CATL_2024_annual_report.pdf": ("\u5b81\u5fb7\u65f6\u4ee3", "catl"),
    "07_PingAn_2024_annual_report.pdf": ("\u4e2d\u56fd\u5e73\u5b89", "\u5e73\u5b89\u96c6\u56e2", "ping an"),
    "08_EFund_HS300_quant_2024_annual_report.pdf": ("\u6613\u65b9\u8fbe\u6caa\u6df1300\u91cf\u5316",),
    "09_EFund_HS300_ETF_link_2024_annual_report.pdf": ("\u6613\u65b9\u8fbe\u6caa\u6df1300", "\u6613\u65b9\u8fbeetf\u8054\u63a5"),
    "10_Southern_CSI500_ETF_2024_annual_report.pdf": ("\u5357\u65b9\u4e2d\u8bc1500", "\u4e2d\u8bc1500etf"),
    "11_PBC_China_Financial_Stability_Report_2024.pdf": (
        "\u4e2d\u56fd\u91d1\u878d\u7a33\u5b9a\u62a5\u544a", "\u91d1\u878d\u7a33\u5b9a\u62a5\u544a",
        "\u4eba\u6c11\u94f6\u884c\u91d1\u878d\u7a33\u5b9a\u62a5\u544a", "financial stability report",
    ),
    "12_CSRC_2024_annual_report.pdf": (
        "\u8bc1\u76d1\u4f1a\u5e74\u62a5", "\u4e2d\u56fd\u8bc1\u76d1\u4f1a\u5e74\u62a5",
        "\u8bc1\u76d1\u4f1a2024\u5e74\u5e74\u62a5", "\u8bc1\u76d1\u4f1a2024\u5e74\u5ea6\u62a5\u544a", "csrc annual report",
    ),
    "13_CSRC_2024_financial_reporting_supervision_report.pdf": ("\u8d22\u52a1\u62a5\u544a\u4f1a\u8ba1\u76d1\u7ba1", "\u8d22\u52a1\u62a5\u544a\u76d1\u7ba1"),
    "14_SZSE_member_investor_education_guideline_2025.pdf": ("\u6df1\u4ea4\u6240\u4f1a\u5458\u6295\u8d44\u8005\u6559\u80b2", "\u6295\u8d44\u8005\u6559\u80b2\u5de5\u4f5c\u6307\u5f15"),
    "15_AMAC_2024_investor_education_network_security.pdf": (
        "\u57fa\u91d1\u4e1a\u534f\u4f1a", "\u4e1c\u6d77\u57fa\u91d1", "\u6295\u8d44\u8005\u6559\u80b2\u4e0e\u7f51\u7edc\u5b89\u5168", "amac",
    ),
    "16_SZSE_2024_315_investor_protection_monthly.pdf": (
        "\u6df1\u4ea4\u6240315", "3\u00b715", "3.15", "\u6295\u8d44\u8005\u4fdd\u62a4\u6708", "\u6295\u6295\u662f\u9053",
    ),
}


# Exact field names provide a transparent lexical signal for tables and
# financial statements, where a dense embedding often favours explanatory
# prose instead of the page containing the requested number.
STRUCTURED_FIELD_TERMS = (
    "\u6295\u8d44\u76ee\u6807", "\u6295\u8d44\u7b56\u7565", "\u4e1a\u7ee9\u6bd4\u8f83\u57fa\u51c6", "\u98ce\u9669\u6536\u76ca\u7279\u5f81",
    "\u57fa\u91d1\u7ecf\u7406", "\u8425\u4e1a\u6536\u5165", "\u5e74\u5ea6\u5229\u6da6", "\u51c0\u5229\u6da6", "\u5f52\u6bcd\u51c0\u5229\u6da6",
    "\u5f52\u6bcd\u8425\u8fd0\u5229\u6da6", "\u4e0d\u826f\u8d37\u6b3e\u7387", "\u62e8\u5907\u8986\u76d6\u7387", "\u8d44\u672c\u5145\u8db3\u7387",
    "\u6838\u5fc3\u4e00\u7ea7\u8d44\u672c\u5145\u8db3\u7387", "\u4e00\u7ea7\u8d44\u672c\u5145\u8db3\u7387", "\u7814\u53d1\u8d39\u7528", "\u7814\u53d1\u6295\u5165",
    "\u52a8\u529b\u7535\u6c60\u7cfb\u7edf", "\u5883\u5916\u6536\u5165", "\u4e2a\u4eba\u5ba2\u6237\u6570", "\u7559\u5b58\u7387",
    "\u57fa\u91d1\u4efd\u989d\u603b\u989d", "\u4efd\u989d\u603b\u989d", "\u603b\u4efd\u989d", "A\u7c7b", "C\u7c7b", "Y\u7c7b",
    "\u51c0\u503c\u589e\u957f\u7387", "\u4e1a\u7ee9\u6bd4\u8f83\u57fa\u51c6\u6536\u76ca\u7387", "\u8ddf\u8e2a\u504f\u79bb\u5ea6",
    "\u8ddf\u8e2a\u8bef\u5dee", "\u73b0\u91d1\u5206\u7ea2", "\u56de\u8d2d\u91d1\u989d", "\u73b0\u573a\u68c0\u67e5", "\u8fdd\u6cd5\u8fdd\u89c4\u6848\u4ef6",
    "\u8d37\u6b3e\u548c\u57ab\u6b3e", "\u8d44\u4ea7\u8d1f\u503a\u7387", "\u524d\u4e94\u5927\u6301\u4ed3", "\u57fa\u91d1\u51c0\u503c", "\u540c\u4e1a\u6b3e\u9879",
    "\u589e\u8bbeY\u7c7b\u4efd\u989d", "\u9996\u6b21\u786e\u8ba4\u65e5", "\u73b0\u91d1\u5206\u7ea2", "\u56de\u8d2d",
    "\u516c\u76ca", "\u4e13\u4e1a", "\u5408\u89c4", "\u5b9e\u6548", "\u98ce\u9669\u63ed\u793a\u4e66",
)

FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "\u8425\u4e1a\u6536\u5165": ("\u8425\u4e1a\u6536\u5165", "operating income"),
    "\u5e74\u5ea6\u5229\u6da6": ("\u5e74\u5ea6\u5229\u6da6", "profit for the year", "profit for year"),
    "\u4e0d\u826f\u8d37\u6b3e\u7387": (
        "\u4e0d\u826f\u8d37\u6b3e\u7387", "non-performing loan ratio",
        "non-performing loan (npl) ratio", "npl ratio",
    ),
    "\u603b\u4efd\u989d": ("\u603b\u4efd\u989d", "\u57fa\u91d1\u4efd\u989d\u603b\u989d", "\u62a5\u544a\u671f\u672b\u57fa\u91d1\u4efd\u989d\u603b\u989d"),
    "\u4e1a\u7ee9\u6bd4\u8f83\u57fa\u51c6\u6536\u76ca\u7387": (
        "\u4e1a\u7ee9\u6bd4\u8f83\u57fa\u51c6\u6536\u76ca\u7387", "\u4e1a\u7ee9\u6bd4\u8f83\u57fa\u51c6\u6536\u76ca\u7387\u2462",
    ),
}

INTENT_ANCHORS = (
    "原则", "目标", "要求", "措施", "方式", "职责", "条件", "范围",
    "标准", "指标", "原因", "变化", "构成", "流程", "期限", "比例",
)

QUERY_STOP_BIGRAMS = {
    "\u4ec0\u4e48", "\u54ea\u4e9b", "\u5982\u4f55", "\u591a\u5c11", "\u5206\u522b", "\u62a5\u544a", "\u5e74\u62a5", "\u62ab\u9732",
    "\u4e2d\u56fd", "\u57fa\u91d1", "\u516c\u53f8", "\u5f53\u5e74", "\u5e74\u672b", "\u622a\u81f3", "\u65b9\u9762",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def hinted_files(question: str) -> set[str]:
    normalized = question.lower()
    matches: list[tuple[int, str]] = []
    for file_name, hints in DOCUMENT_HINTS.items():
        for hint in hints:
            if hint.lower() in normalized:
                matches.append((len(hint), file_name))
    if not matches:
        return set()

    # Prefer the most specific document name. For example, the full phrase
    # for the quantitative-enhanced fund wins over the shared "HS300" prefix.
    longest = max(length for length, _ in matches)
    selected = {file_name for length, file_name in matches if length == longest}
    years = re.findall(r"20\d{2}", normalized)
    if years:
        year_selected = {file_name for file_name in selected if any(year in file_name for year in years)}
        if year_selected:
            selected = year_selected
    return selected


def structured_fields(question: str) -> tuple[str, ...]:
    """Return exact report field names explicitly asked for in a question."""
    normalized = re.sub(r"\s+", "", question).lower()
    return tuple(field for field in STRUCTURED_FIELD_TERMS if field.lower() in normalized)


def asks_for_numeric_fact(question: str) -> bool:
    return bool(
        re.search(r"(?:\u591a\u5c11|\u91d1\u989d|\u6bd4\u4f8b|\u5360\u6bd4|\u589e\u957f\u7387|\u6536\u76ca\u7387|\u65e5\u671f|\u4f55\u65f6|\u5206\u522b\u662f)", question)
    )


def chinese_bigrams(text: str) -> set[str]:
    compact = re.sub(r"[^\u4e00-\u9fff]", "", text)
    return {
        compact[index : index + 2]
        for index in range(max(0, len(compact) - 1))
        if compact[index : index + 2] not in QUERY_STOP_BIGRAMS
    }


def lexical_query_terms(question: str, fields: tuple[str, ...]) -> tuple[str, ...]:
    """Extract transparent query terms used only for reranking."""
    terms = set(fields)
    for field in fields:
        terms.update(FIELD_ALIASES.get(field, (field,)))
    terms.update(re.findall(r"(?:\d+(?:\.\d+)?%?|[A-Za-z]+\d*)", question))
    terms.update(chinese_bigrams(question))
    return tuple(sorted((term for term in terms if len(term) >= 2), key=lambda item: (-len(item), item)))


def lexical_coverage(text: str, terms: tuple[str, ...]) -> float:
    if not terms:
        return 0.0
    compact = re.sub(r"\s+", "", text).lower()
    weights = [min(len(term), 8) ** 1.35 for term in terms]
    matched = sum(
        weight
        for term, weight in zip(terms, weights)
        if re.sub(r"\s+", "", term).lower() in compact
    )
    return matched / sum(weights)


def intent_anchor_coverage(question: str, text: str) -> float:
    """Reward passages containing the answer type explicitly named by a question."""
    anchors = tuple(anchor for anchor in INTENT_ANCHORS if anchor in question)
    if not anchors:
        return 0.0
    compact = re.sub(r"\s+", "", text)
    return sum(anchor in compact for anchor in anchors) / len(anchors)


def field_value_coverage(text: str, fields: tuple[str, ...]) -> tuple[float, float]:
    """Return field coverage and field-near-number coverage."""
    if not fields:
        return 0.0, 0.0
    compact = re.sub(r"\s+", "", text)
    field_hits = 0
    value_hits = 0
    for field in fields:
        positions = []
        for alias in FIELD_ALIASES.get(field, (field,)):
            compact_alias = re.sub(r"\s+", "", alias).lower()
            position = compact.lower().find(compact_alias)
            if position >= 0:
                positions.append((position, compact_alias))
        if not positions:
            continue
        position, matched_alias = min(positions, key=lambda item: item[0])
        field_hits += 1
        window = compact[max(0, position - 30) : position + len(matched_alias) + 100]
        if re.search(r"\d[\d,]*(?:\.\d+)?(?:%|\u4ebf\u5143|\u4e07\u5143|\u5343\u5143|\u4efd|\u5bb6|\u4e2a\u57fa\u70b9|\u65e5)?", window):
            value_hits += 1
    total = len(fields)
    return field_hits / total, value_hits / total


def cross_reference_penalty(text: str, fields: tuple[str, ...]) -> float:
    compact = re.sub(r"\s+", "", text)
    if not any(cue in compact for cue in ("\u8be6\u89c1", "\u53c2\u89c1", "\u89c1\u7b2c", "\u7d22\u5f15")):
        return 0.0
    _, value_coverage = field_value_coverage(text, fields)
    return 0.12 if not fields or value_coverage == 0 else 0.04


def period_scope_score(question: str, text: str) -> float:
    """Prefer the table row matching the requested period and share class."""
    requested = tuple(
        period for period in (
            "\u8fc7\u53bb\u4e09\u4e2a\u6708", "\u8fc7\u53bb\u516d\u4e2a\u6708", "\u8fc7\u53bb\u4e00\u5e74",
            "\u8fc7\u53bb\u4e09\u5e74", "\u8fc7\u53bb\u4e94\u5e74", "\u81ea\u57fa\u91d1\u5408\u540c\u751f\u6548\u8d77\u81f3\u4eca",
            "\u6210\u7acb\u4ee5\u6765", "\u672c\u62a5\u544a\u671f", "\u62a5\u544a\u671f\u672b",
        ) if period in question
    )
    if not requested:
        return 0.0
    compact = re.sub(r"\s+", "", text)
    score = sum(period in compact for period in requested) / len(requested)
    if "\u8fc7\u53bb\u4e00\u5e74" in requested and "\u81ea\u57fa\u91d1\u5408\u540c\u751f\u6548\u8d77\u81f3\u4eca" in compact:
        score -= 0.25

    # Fund performance tables often continue across chunks. Require the
    # requested share-class heading to occur before the requested period.
    class_match = re.search(r"(?:ETF\u8054\u63a5\s*)?([ACY])(?:\u7c7b)?", question, flags=re.IGNORECASE)
    if class_match:
        share_class = class_match.group(1).upper()
        class_patterns = (
            rf"\u8054\u63a5{share_class}(?:\u7c7b)?", rf"{share_class}\u7c7b", rf"\u4efd\u989d\u7c7b\u522b{share_class}",
        )
        period_position = min(
            (compact.find(period) for period in requested if compact.find(period) >= 0),
            default=-1,
        )
        class_positions = [
            match.start()
            for pattern in class_patterns
            for match in re.finditer(pattern, compact, flags=re.IGNORECASE)
        ]
        if class_positions and period_position >= 0 and any(position < period_position for position in class_positions):
            score += 0.75
        elif not class_positions:
            score -= 0.35
    return score


def explanatory_evidence_score(question: str, text: str) -> float:
    """Reward evidence that explains a change rather than merely naming it."""
    if not any(cue in question for cue in ("\u5982\u4f55\u89e3\u91ca", "\u4e3a\u4ec0\u4e48", "\u539f\u56e0", "\u4e3b\u8981\u56e0\u7d20")):
        return 0.0
    compact = re.sub(r"\s+", "", text)
    reasoning_cues = ("\u5177\u4f53\u6765\u770b", "\u4e0a\u5347", "\u4e0b\u964d", "\u6536\u7a84", "\u6269\u5927", "\u4e2a\u57fa\u70b9")
    score = sum(cue in compact for cue in reasoning_cues) / len(reasoning_cues)
    if "\u503a\u5238\u5e02\u573a" in question:
        bond_cues = ("\u77ed\u671f\u503a\u5238", "\u957f\u671f\u503a\u5238", "\u56fd\u503a\u671f\u9650\u5229\u5dee", "1\u5e74\u671f", "10\u5e74\u671f")
        score += sum(cue in compact for cue in bond_cues) / len(bond_cues)
        if "\u80a1\u7968\u5e02\u573a\u538b\u529b" in compact and not any(cue in compact for cue in bond_cues):
            score -= 0.5
    return score


def wants_domestic_evidence(question: str, include_international_cases: bool) -> bool:
    """Detect a question about China/domestic conditions, not foreign examples."""
    if include_international_cases:
        return False
    normalized = question.lower()
    domestic_cues = ("\u4e2d\u56fd", "\u6211\u56fd", "\u56fd\u5185")
    foreign_target_cues = (
        "\u7f8e\u56fd", "\u82f1\u56fd", "\u65e5\u672c", "\u6b27\u76df", "\u6b27\u5143\u533a",
        "\u6d77\u5916", "\u56fd\u9645", "\u5168\u7403", "international", "global",
    )
    return any(cue in normalized for cue in domestic_cues) and not any(
        cue in normalized for cue in foreign_target_cues
    )


def evidence_context(text: str) -> str:
    """Label passages that are clearly foreign or international case studies."""
    normalized = text.lower()
    international_markers = (
        "\u7f8e\u56fd", "\u82f1\u56fd", "\u65e5\u672c", "\u6b27\u76df", "\u6b27\u5143\u533a",
        "\u6d77\u5916", "\u6b27\u7f8e", "\u4e3b\u8981\u53d1\u8fbe\u7ecf\u6d4e\u4f53",
        "\u56fd\u9645\u91d1\u878d\u76d1\u7ba1", "\u5168\u7403\u7cfb\u7edf\u91cd\u8981\u6027\u94f6\u884c",
    )
    return "international_case" if any(marker in normalized for marker in international_markers) else "general_or_domestic"


def retrieve_rows(
    rows: list[dict],
    index: "faiss.Index",
    question_vector: "np.ndarray",
    question: str,
    top_k: int = 4,
    all_documents: bool = False,
    include_international_cases: bool = False,
) -> tuple[set[str], bool, tuple[str, ...], list[dict]]:
    """Rank cited rows. Shared by the interactive query and batch evaluator."""
    files = set() if all_documents else hinted_files(question)
    candidate_indices = [
        i for i, row in enumerate(rows) if not files or row["file_name"] in files
    ]
    if not candidate_indices:
        raise ValueError("The named document has no indexed passages.")

    vectors = index.reconstruct_n(0, index.ntotal)
    semantic_scores = vectors[candidate_indices] @ question_vector
    ranking_scores = semantic_scores.copy()
    fields = structured_fields(question)
    terms = lexical_query_terms(question, fields)
    numeric_question = asks_for_numeric_fact(question)
    rerank_details: list[dict[str, float]] = []
    for position, row_index in enumerate(candidate_indices):
        text = rows[row_index]["text"]
        lexical_score = lexical_coverage(text, terms)
        intent_score = intent_anchor_coverage(question, text)
        field_coverage, value_coverage = field_value_coverage(text, fields)
        reference_penalty = cross_reference_penalty(text, fields)
        period_score = period_scope_score(question, text)
        explanation_score = explanatory_evidence_score(question, text)
        numeric_bonus = 0.0
        if numeric_question:
            if re.search(r"\d[\d,]*(?:\.\d+)?(?:%|\u4ebf\u5143|\u4e07\u5143|\u5343\u5143|\u4efd|\u5bb6|\u4e2a\u57fa\u70b9)", text):
                numeric_bonus = 0.04
            elif not re.search(r"\d", text):
                numeric_bonus = -0.04
        ranking_scores[position] += (
            0.20 * lexical_score
            + 0.18 * intent_score
            + 0.15 * field_coverage
            + 0.22 * value_coverage
            + 0.28 * period_score
            + 0.30 * explanation_score
            + numeric_bonus
            - reference_penalty
        )
        rerank_details.append(
            {
                "lexical_score": lexical_score,
                "intent_anchor_coverage": intent_score,
                "field_coverage": field_coverage,
                "value_coverage": value_coverage,
                "period_scope_score": period_score,
                "explanatory_evidence_score": explanation_score,
                "numeric_bonus": numeric_bonus,
                "cross_reference_penalty": reference_penalty,
            }
        )
    domestic_preference = wants_domestic_evidence(question, include_international_cases)
    if domestic_preference:
        for position, row_index in enumerate(candidate_indices):
            if evidence_context(rows[row_index]["text"]) == "international_case":
                ranking_scores[position] -= 0.08

    # Keep unique pages.  The old implementation could return two chunks from
    # the same page and waste a Top-K slot while omitting the correct table.
    ranked_positions: list[int] = []
    seen_pages: set[tuple[str, int]] = set()
    for raw_position in np.argsort(-ranking_scores):
        position = int(raw_position)
        row = rows[candidate_indices[position]]
        page_key = (row["file_name"], int(row["page"]))
        if page_key in seen_pages:
            continue
        seen_pages.add(page_key)
        ranked_positions.append(position)
        if len(ranked_positions) >= min(top_k, len(candidate_indices)):
            break
    results: list[dict] = []
    for rank, position in enumerate(ranked_positions, start=1):
        row_index = candidate_indices[position]
        row = rows[row_index]
        if files and row["file_name"] not in files:
            raise RuntimeError("Document-scope check failed; do not use this result.")
        results.append({
            "rank": rank,
            "semantic_score": float(semantic_scores[int(position)]),
            "ranking_score": float(ranking_scores[int(position)]),
            "rerank": rerank_details[position],
            "context": evidence_context(row["text"]),
            "row": row,
        })
    return files, domestic_preference, fields, results


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Question to retrieve from the local PDF corpus.")
    parser.add_argument("--index-dir", type=Path, default=project_root / "rag_docs" / "index")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--all-documents", action="store_true", help="Search every PDF, even if a document name is detected.")
    parser.add_argument(
        "--include-international-cases", action="store_true",
        help="Do not down-rank foreign case studies for questions about China.",
    )
    args = parser.parse_args()

    metadata_path = args.index_dir / "index_metadata.json"
    if not metadata_path.exists():
        raise SystemExit("Index not found. Run build_rag_index.py first.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    rows = read_jsonl(args.index_dir / "index_rows.jsonl")
    index = faiss.read_index(str(args.index_dir / "faiss.index"))
    model = SentenceTransformer(metadata["embedding_model"], device=args.device)
    query = np.asarray(
        model.encode([args.question], normalize_embeddings=True, convert_to_numpy=True), dtype="float32"
    )

    try:
        files, domestic_preference, fields, results = retrieve_rows(
            rows, index, query[0], args.question, args.top_k,
            args.all_documents, args.include_international_cases,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Question: {args.question}\n")
    if files:
        print(f"Document scope: {', '.join(sorted(files))}\n")
    else:
        print("Document scope: all indexed PDFs\n")
    if domestic_preference:
        print("Evidence preference: domestic passages; foreign case studies are down-ranked.\n")
    if fields:
        print(f"Structured-field boost: {', '.join(fields)}\n")
    for result in results:
        row = result["row"]
        if files and row["file_name"] not in files:
            raise RuntimeError("Document-scope check failed; do not use this result.")
        citation = f"[{row['title']}, p.{row['page']}]"
        print(f"#{result['rank']} score={result['semantic_score']:.4f} context={result['context']} {citation}")
        print(f"source: {row['source_url']}")
        print(row["text"])
        print()


if __name__ == "__main__":
    main()
