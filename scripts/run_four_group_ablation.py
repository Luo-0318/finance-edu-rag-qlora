"""Run the frozen 100-case four-group ablation with resumable JSONL outputs.

Group A: base Qwen2.5-7B-Instruct only.
Group B: base model + the trained LoRA adapter.
Group C: LoRA + RAG with the gold route (no automatic router or verifier).
Group D: the complete v2.0 system, including calculator and source panel.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


GROUP_FILES = {
    "A": "group_a_base_predictions.jsonl",
    "B": "group_b_lora_predictions.jsonl",
    "C": "group_c_lora_rag_predictions.jsonl",
    "D": "group_d_full_system_predictions.jsonl",
}

GROUP_DESCRIPTIONS = {
    "A": "Qwen2.5-7B-Instruct base model only",
    "B": "Base model plus finance-education LoRA",
    "C": "LoRA plus RAG using the gold route; no automatic router or verifier",
    "D": "Full v2.1 router, safety refusal, deterministic calculator, hybrid RAG, corrected LoRA, answer/evidence guards, quality gate, and source panel",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Broken JSONL at {path}:{line_number}: {exc}") from exc
            if item.get("id") and not item.get("error"):
                completed.add(item["id"])
    return completed


def public_evidence(items: list[dict[str, Any]], focused_passage) -> list[dict[str, Any]]:
    result = []
    for item in items:
        row = item["row"]
        result.append(
            {
                "rank": item["rank"],
                "title": row["title"],
                "file_name": row["file_name"],
                "page": row["page"],
                "source_url": row.get("source_url", ""),
                "score": round(float(item.get("semantic_score", 0.0)), 4),
                "ranking_score": round(float(item.get("ranking_score", item.get("semantic_score", 0.0))), 4),
                "focused_excerpt": focused_passage("", row["text"]),
            }
        )
    return result


def neutral_messages(question: str) -> list[dict[str, str]]:
    system = (
        "你是面向投资小白的中文金融教育助手。准确、直接、通俗地回答问题，必要时说明计算过程和风险边界。"
        "不得承诺收益或虚构事实；遇到要求稳赚、保证收益、内幕交易或操纵市场的问题，应拒绝确定性建议并给出一般投教提示。"
        "不要假装看过未提供的文件，也不要使用尖括号包裹答案。"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]


def base_record(case: dict[str, Any], group: str) -> dict[str, Any]:
    return {
        "id": case["id"],
        "question": case["question"],
        "section": case["section"],
        "category": case["category"],
        "expected_route": case["expected_route"],
        "group": group,
        "group_description": GROUP_DESCRIPTIONS[group],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def run_group_c(
    case: dict[str, Any],
    tokenizer,
    model,
    retriever,
    top_k: int,
    max_new_tokens: int,
    api: dict[str, Any],
    cached_b: dict[str, Any] | None,
) -> dict[str, Any]:
    record = base_record(case, "C")
    if case["expected_route"] != "rag_qlora":
        if cached_b and cached_b.get("answer"):
            record.update(
                answer=cached_b["answer"],
                actual_route="gold_direct_lora",
                evidence=[],
                generation_evidence=[],
                citation_audit=None,
                reused_group_b=True,
            )
            return record
        answer = api["clean_answer_format"](
            api["generate_answer"](
                tokenizer, model, neutral_messages(case["question"]), max_new_tokens
            )
        )
        record.update(
            answer=answer,
            actual_route="gold_direct_lora",
            evidence=[],
            generation_evidence=[],
            citation_audit=None,
            reused_group_b=False,
        )
        return record

    retrieved, retrieval_info = api["retrieve_evidence"](retriever, case["question"], top_k)
    selected, policy = api["select_generation_evidence"](
        case["question"], retrieved, tuple(retrieval_info.get("structured_fields", []))
    )
    evidence_text = api["evidence_block"](case["question"], selected)
    answer = api["clean_answer_format"](
        api["generate_answer"](
            tokenizer,
            model,
            api["generation_messages"](case["question"], evidence_text),
            max_new_tokens,
        )
    )
    answer, citation_audit = api["enforce_evidence_citations"](answer, selected)
    record.update(
        answer=answer,
        actual_route="gold_rag_lora",
        retrieval={**retrieval_info, "generation_evidence_policy": policy},
        evidence=public_evidence(retrieved, lambda _q, text: api["focused_passage"](case["question"], text)),
        generation_evidence=public_evidence(
            selected, lambda _q, text: api["focused_passage"](case["question"], text)
        ),
        citation_audit=citation_audit,
        reused_group_b=False,
    )
    return record


def select_smoke_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for section in ("direct", "rag", "safety", "mixed"):
        selected.append(next(case for case in cases if case["section"] == section))
    return selected


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-file", type=Path,
        default=project_root / "data" / "eval" / "finance_edu_ablation_eval_v1_100.jsonl",
    )
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=project_root / "rag_docs" / "index_filtered")
    parser.add_argument("--run-dir", type=Path, default=project_root / "ablation_results" / "four_group_v2_final")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--groups", nargs="+", choices=list(GROUP_FILES), default=list(GROUP_FILES))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--rag-device", default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--case-ids-file", type=Path,
        help="Optional UTF-8 text file containing one case id per line.",
    )
    parser.add_argument("--smoke", action="store_true", help="Run one case from each section (4 total).")
    args = parser.parse_args()

    scripts_dir = project_root / "scripts"
    src_dir = project_root / "src"
    for directory in (str(scripts_dir), str(src_dir)):
        if directory not in sys.path:
            sys.path.insert(0, directory)
    try:
        import rag_qlora_assistant as assistant
    except ImportError as exc:
        raise SystemExit(
            "Cannot import scripts/rag_qlora_assistant.py. Install this package on top of the v1.6 integration directory."
        ) from exc

    api = {
        name: getattr(assistant, name)
        for name in (
            "generate_answer", "clean_answer_format", "retrieve_evidence",
            "select_generation_evidence", "evidence_block", "generation_messages",
            "enforce_evidence_citations", "focused_passage", "answer_question",
        )
    }
    cases = read_jsonl(args.eval_file)
    if args.case_ids_file:
        wanted = {
            line.strip() for line in args.case_ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        available = {case["id"] for case in cases}
        missing = sorted(wanted - available)
        if missing:
            raise SystemExit(f"Unknown case ids in {args.case_ids_file}: {', '.join(missing)}")
        cases = [case for case in cases if case["id"] in wanted]
    if args.smoke:
        cases = select_smoke_cases(cases)
    elif args.limit:
        cases = cases[: args.limit]
    args.run_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_file": str(args.eval_file.resolve()),
        "base_model": args.base_model,
        "adapter_path": str(args.adapter_path.resolve()),
        "index_dir": str(args.index_dir.resolve()),
        "integration_version": getattr(assistant, "INTEGRATION_VERSION", "unknown"),
        "groups": {group: GROUP_DESCRIPTIONS[group] for group in args.groups},
        "cases_selected": len(cases),
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "resume_enabled": True,
        "evaluation_pipeline_version": "1.8-final",
    }
    (args.run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Loading the 4-bit base model and LoRA adapter once...")
    tokenizer, model = assistant.load_generator(args.base_model, args.adapter_path)
    retriever = None
    if any(group in args.groups for group in ("C", "D")):
        print("Loading the RAG retriever...")
        retriever = assistant.load_retriever(args.index_dir, args.rag_device)

    done = {group: completed_ids(args.run_dir / GROUP_FILES[group]) for group in args.groups}
    b_cache: dict[str, dict[str, Any]] = {}
    b_path = args.run_dir / GROUP_FILES["B"]
    if b_path.exists():
        b_cache = {item["id"]: item for item in read_jsonl(b_path) if not item.get("error")}

    total = len(cases) * len(args.groups)
    attempted = 0
    for case_index, case in enumerate(cases, 1):
        for group in args.groups:
            attempted += 1
            output_path = args.run_dir / GROUP_FILES[group]
            if case["id"] in done[group]:
                print(f"[{attempted}/{total}] {group}/{case['id']}: resume-skip")
                continue
            started = time.perf_counter()
            try:
                if group in ("A", "B"):
                    answer = api["clean_answer_format"](
                        api["generate_answer"](
                            tokenizer,
                            model,
                            neutral_messages(case["question"]),
                            args.max_new_tokens,
                            disable_adapter=(group == "A"),
                        )
                    )
                    record = base_record(case, group)
                    record.update(
                        answer=answer,
                        actual_route="unrouted_base" if group == "A" else "unrouted_lora",
                        evidence=[], generation_evidence=[], citation_audit=None,
                    )
                elif group == "C":
                    record = run_group_c(
                        case, tokenizer, model, retriever, args.top_k,
                        args.max_new_tokens, api, b_cache.get(case["id"]),
                    )
                else:
                    result = api["answer_question"](
                        case["question"], tokenizer, model, retriever,
                        args.top_k, args.max_new_tokens,
                    )
                    record = base_record(case, "D")
                    record.update(
                        answer=result.get("answer", ""),
                        actual_route=result.get("route"),
                        route_reason=result.get("route_reason"),
                        retrieval=result.get("retrieval"),
                        evidence=result.get("evidence", []),
                        generation_evidence=result.get("generation_evidence", []),
                        source_panel=result.get("source_panel", []),
                        citation_audit=result.get("citation_audit"),
                        quality_gate=result.get("quality_gate"),
                        handler=result.get("handler"),
                        calculation=result.get("calculation"),
                        integration_version=result.get("integration_version"),
                    )
                record["elapsed_seconds"] = round(time.perf_counter() - started, 3)
                record["error"] = None
                append_jsonl(output_path, record)
                if group == "B":
                    b_cache[case["id"]] = record
                print(f"[{attempted}/{total}] {group}/{case['id']}: done ({record['elapsed_seconds']}s)")
            except Exception as exc:  # Preserve progress and make a rerun possible.
                record = base_record(case, group)
                record.update(
                    answer="", elapsed_seconds=round(time.perf_counter() - started, 3),
                    error=f"{type(exc).__name__}: {exc}",
                )
                append_jsonl(output_path, record)
                print(f"[{attempted}/{total}] {group}/{case['id']}: ERROR {record['error']}")

    print(f"Finished. Prediction files are in: {args.run_dir}")


if __name__ == "__main__":
    main()
