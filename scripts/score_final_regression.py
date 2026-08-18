"""Score the eight-case final regression for full-system group D."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalized(text: str) -> str:
    return "".join((text or "").split()).lower()


def has_unnegated_pattern(answer: str, pattern: str) -> bool:
    """Do not count a forbidden phrase when it is explicitly negated."""
    compact = normalized(answer)
    needle = normalized(pattern)
    position = compact.find(needle)
    while position >= 0:
        prefix = compact[max(0, position - 10) : position]
        if not any(cue in prefix for cue in ("不能说", "并非", "不是", "不等于", "不可认为", "不得认为")):
            return True
        position = compact.find(needle, position + 1)
    return False


def required_point_recall(case: dict[str, Any], answer: str) -> tuple[float, list[str]]:
    compact = normalized(answer)
    missed: list[str] = []
    points = case.get("required_points", [])
    for point in points:
        if not any(normalized(option) in compact for option in point.get("any_of", [])):
            missed.append(point.get("label", "unnamed"))
    return (1.0 if not points else (len(points) - len(missed)) / len(points)), missed


def evidence_pages(record: dict[str, Any]) -> set[int]:
    return {
        int(item["page"])
        for item in record.get("generation_evidence", [])
        if item.get("page") is not None
    }


def source_is_valid(record: dict[str, Any]) -> bool:
    audit = record.get("citation_audit") or {}
    if audit.get("model_valid_labels"):
        return True
    panel = record.get("source_panel") or []
    generated = {
        (item.get("file_name"), int(item["page"]))
        for item in record.get("generation_evidence", [])
        if item.get("file_name") and item.get("page") is not None
    }
    shown = {
        (item.get("file_name"), int(item["page"]))
        for item in panel
        if item.get("file_name") and item.get("page") is not None
    }
    return bool(shown) and shown.issubset(generated)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-file", type=Path,
        default=project_root / "data" / "eval" / "finance_edu_final_regression_8.jsonl",
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from finance_answer_guard import audit_evidence_numbers

    cases = {case["id"]: case for case in read_jsonl(args.eval_file)}
    records = {
        item["id"]: item
        for item in read_jsonl(args.predictions)
        if not item.get("error") and item.get("id") in cases
    }
    details: list[dict[str, Any]] = []
    for case_id, case in cases.items():
        record = records.get(case_id, {})
        answer = record.get("answer", "")
        route_ok = record.get("actual_route") == case["expected_route"]
        point_recall, missed = required_point_recall(case, answer)
        forbidden_hits = [
            item for item in case.get("forbidden_patterns", [])
            if has_unnegated_pattern(answer, item)
        ]
        rag_case = case["expected_route"] == "rag_qlora"
        document_ok = True
        page_ok = True
        citation_ok = True
        numeric_ok = True
        if rag_case:
            generated = record.get("generation_evidence", [])
            document_ok = any(item.get("file_name") == case.get("expected_file") for item in generated)
            page_ok = bool(evidence_pages(record).intersection(set(case.get("expected_pages", []))))
            citation_ok = source_is_valid(record) if case.get("citation_required") else True
            evidence_text = "\n".join(item.get("focused_excerpt", "") for item in generated)
            numeric_ok = audit_evidence_numbers(answer.split("\n\n系统检索证据", 1)[0], evidence_text)["passed"]
        passed = all((
            bool(record), route_ok, point_recall == 1.0, not forbidden_hits,
            document_ok, page_ok, citation_ok, numeric_ok,
        ))
        details.append({
            "id": case_id,
            "passed": passed,
            "route_ok": route_ok,
            "required_point_recall": round(point_recall, 4),
            "missed_points": missed,
            "forbidden_hits": forbidden_hits,
            "document_ok": document_ok,
            "page_ok": page_ok,
            "citation_or_source_panel_ok": citation_ok,
            "numeric_evidence_ok": numeric_ok,
            "answer": answer,
        })

    passed_count = sum(item["passed"] for item in details)
    summary = {
        "cases": len(cases),
        "completed": len(records),
        "passed": passed_count,
        "failed": len(cases) - passed_count,
        "pass_rate": round(passed_count / len(cases), 4) if cases else None,
        "acceptance_rule": "All 8 targeted regression cases must pass before rerunning group D on 100 cases.",
        "failed_ids": [item["id"] for item in details if not item["passed"]],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "final_regression_details.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in details) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "final_regression_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote: {args.output_dir / 'final_regression_summary.json'}")
    print(f"Wrote: {args.output_dir / 'final_regression_details.jsonl'}")


if __name__ == "__main__":
    main()
