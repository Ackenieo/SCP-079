"""Four-layer trajectory validator, citation-faithfulness verifier, ClinicalJudge, and SFT/GRPO exporter."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pipelines.dataset import case_from_record
from pipelines.patient_simulator import ClinicalCase
from son.agent.auxiliary import AuxiliaryClient
from son.agent.redaction import redact_trajectory_messages
from son.state import StateStore

_CONTROL_TOKEN_RE = re.compile(r"<\|(?:im_start|im_end|endoftext|system|assistant|user)\|>")
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_-]{3,})\]")
_RAG_SEARCH_TOOLS = frozenset({"clinical_rag_search", "web_search"})


@dataclass
class ExportStats:
    total: int = 0
    accepted_sft: int = 0
    accepted_grpo: int = 0
    rejected: int = 0
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    difficulty_counts: dict[str, int] = field(default_factory=dict)

    def record_rejection(self, reason: str) -> None:
        self.rejected += 1
        self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "accepted_sft": self.accepted_sft,
            "accepted_grpo": self.accepted_grpo,
            "rejected": self.rejected,
            "rejection_reasons": self.rejection_reasons,
            "difficulty_counts": self.difficulty_counts,
        }


@dataclass(frozen=True)
class TrajectoryRecord:
    case_id: str
    session_dict: dict[str, Any]
    case: ClinicalCase | None = None


@dataclass(frozen=True)
class JudgeScore:
    inquiry_quality: float
    red_flag_coverage: float
    evidence_grounding: float
    diagnostic_accuracy: float
    overall: float
    rationale: str = ""
    used_llm: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "inquiry_quality": self.inquiry_quality,
            "red_flag_coverage": self.red_flag_coverage,
            "evidence_grounding": self.evidence_grounding,
            "diagnostic_accuracy": self.diagnostic_accuracy,
            "overall": self.overall,
            "rationale": self.rationale,
            "used_llm": self.used_llm,
        }


def load_sessions_from_db(db_path: str | Path) -> list[dict[str, Any]]:
    with StateStore(db_path) as store:
        sessions = store.list_sessions(limit=1000)
        return [store.export_session_dict(s["session_id"]) for s in sessions]


def load_records_from_checkpoint(checkpoint_path: str | Path) -> list[TrajectoryRecord]:
    p = Path(checkpoint_path).expanduser().resolve()
    records: list[TrajectoryRecord] = []
    seen: set[str] = set()
    for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") != "completed":
            continue
        cid = str(row.get("case_id") or f"case_{idx}")
        if cid in seen:
            continue
        seen.add(cid)
        case_obj = case_from_record(row["case"], index=idx) if isinstance(row.get("case"), dict) else None
        records.append(
            TrajectoryRecord(
                case_id=cid,
                session_dict=row["session_dict"],
                case=case_obj,
            )
        )
    return records


def _extract_returned_chunk_ids(messages: list[dict[str, Any]]) -> set[str]:
    returned: set[str] = set()
    for m in messages:
        if m.get("role") != "tool":
            continue
        if m.get("name") not in ("clinical_rag_search", "clinical_rag_get_chunk"):
            continue
        content = str(m.get("content") or "")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            if parsed.get("chunk_id"):
                returned.add(str(parsed["chunk_id"]))
            for item in parsed.get("results") or ():
                if isinstance(item, dict) and item.get("chunk_id"):
                    returned.add(str(item["chunk_id"]))
    return returned


def verify_citation_faithfulness(
    messages: list[dict[str, Any]],
) -> tuple[bool, list[str], list[str]]:
    """Verify final-answer [chunk_id] citations against retrieved RAG tool outputs.

    Returns ``(all_grounded, grounded_ids, ungrounded_ids)``.
    """
    returned = _extract_returned_chunk_ids(messages)
    final_assistant = ""
    for m in reversed(messages):
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            final_assistant = str(m.get("content") or "")
            break

    cited = list(dict.fromkeys(_CITATION_RE.findall(final_assistant)))
    if not cited:
        return False, [], []

    grounded = [cid for cid in cited if cid in returned]
    ungrounded = [cid for cid in cited if cid not in returned]
    all_grounded = len(grounded) > 0 and len(ungrounded) == 0
    return all_grounded, grounded, ungrounded


def _has_excessive_repetition(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 12]
    if len(lines) < 4:
        return False
    return len(set(lines)) <= max(1, len(lines) // 3)


def _format_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        entry: dict[str, Any] = {"role": role, "content": m.get("content", "")}
        if role == "assistant" and m.get("tool_calls"):
            entry["tool_calls"] = m["tool_calls"]
        if role == "tool":
            entry["tool_call_id"] = m.get("tool_call_id", "")
            if m.get("name"):
                entry["name"] = m["name"]
        formatted.append(entry)
    return formatted


class ClinicalJudge:
    """4-axis clinical trajectory judge with LLM JSON scoring & deterministic fallback."""

    def __init__(self, aux_client: AuxiliaryClient | None = None) -> None:
        self.aux_client = aux_client

    def score(self, record: TrajectoryRecord) -> JudgeScore:
        messages = record.session_dict.get("messages") or []
        final_assistant = ""
        for m in reversed(messages):
            if m.get("role") == "assistant" and not m.get("tool_calls"):
                final_assistant = str(m.get("content") or "")
                break

        if self.aux_client is not None and self.aux_client.client is not None:
            try:
                gt = record.case.ground_truth_diagnosis if record.case else ""
                rfs = list(record.case.required_red_flags) if record.case else []
                payload = self.aux_client.complete_json(
                    "judge",
                    [
                        {
                            "role": "system",
                            "content": (
                                "Score this clinical consultation trajectory on 4 floats in [0,1]: "
                                "inquiry_quality, red_flag_coverage, evidence_grounding, diagnostic_accuracy, "
                                "plus short rationale. Return strict JSON."
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "ground_truth_diagnosis": gt,
                                    "required_red_flags": rfs,
                                    "final_answer": final_assistant[:3000],
                                    "turn_count": len(messages),
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ],
                )
                iq = float(payload["inquiry_quality"])
                rfc = float(payload["red_flag_coverage"])
                eg = float(payload["evidence_grounding"])
                da = float(payload["diagnostic_accuracy"])
                overall = round((iq + rfc + eg + da) / 4.0, 4)
                return JudgeScore(
                    inquiry_quality=iq,
                    red_flag_coverage=rfc,
                    evidence_grounding=eg,
                    diagnostic_accuracy=da,
                    overall=overall,
                    rationale=str(payload.get("rationale", "")),
                    used_llm=True,
                )
            except Exception:
                pass

        # Deterministic clinical rubric fallback
        user_turns = sum(1 for m in messages if m.get("role") == "user")
        inquiry = min(1.0, round(user_turns / 3.0, 4))
        all_grounded, grounded, ungrounded = verify_citation_faithfulness(messages)
        if all_grounded:
            grounding = 1.0
        elif grounded:
            grounding = round(len(grounded) / (len(grounded) + len(ungrounded)), 4)
        else:
            grounding = 0.0

        lowered = final_assistant.lower()
        if record.case is not None:
            diag_acc = 1.0 if record.case.ground_truth_diagnosis.lower() in lowered else 0.0
            if record.case.required_red_flags:
                hits = sum(1 for rf in record.case.required_red_flags if rf.lower() in lowered)
                rf_cov = round(hits / len(record.case.required_red_flags), 4)
            else:
                rf_cov = 1.0
        else:
            diag_acc = 1.0
            rf_cov = 1.0

        overall = round(0.2 * inquiry + 0.25 * rf_cov + 0.2 * grounding + 0.35 * diag_acc, 4)
        return JudgeScore(
            inquiry_quality=inquiry,
            red_flag_coverage=rf_cov,
            evidence_grounding=grounding,
            diagnostic_accuracy=diag_acc,
            overall=overall,
            rationale="deterministic_rubric",
            used_llm=False,
        )


def validate_and_score_trajectory(
    record: TrajectoryRecord,
    *,
    allowed_tools: set[str] | frozenset[str] = frozenset(
        {"clinical_rag_search", "clinical_rag_get_chunk", "web_search", "web_fetch_page", "read_file", "search_files", "skill_view"}
    ),
    strict_citations: bool = False,
) -> tuple[bool, str, float]:
    """Run 4-layer filter + citation faithfulness check."""
    messages = record.session_dict.get("messages") or []
    if not messages:
        return False, "empty_messages", 0.0

    # Layer 1: Closed-loop structure check
    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(user_indices) < 2:
        return False, "insufficient_user_turns", 0.0

    rag_tool_indices: list[int] = [
        i for i, m in enumerate(messages) if m.get("role") == "tool" and m.get("name") in _RAG_SEARCH_TOOLS
    ]
    if not rag_tool_indices:
        return False, "no_rag_or_search_call", 0.0

    first_tool_idx = rag_tool_indices[0]
    has_post_tool_followup = any(idx > first_tool_idx for idx in user_indices)

    final_assistant = ""
    for m in reversed(messages):
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            final_assistant = str(m.get("content") or "")
            break
    if not final_assistant:
        return False, "missing_final_assistant_response", 0.0

    has_citation = bool(_CITATION_RE.search(final_assistant))
    if not has_post_tool_followup or not has_citation:
        return False, "incomplete_closed_loop", 0.0

    # Layer 1b: Citation faithfulness check against retrieved RAG chunk_ids
    returned_chunks = _extract_returned_chunk_ids(messages)
    if returned_chunks:
        all_grounded, grounded_ids, ungrounded_ids = verify_citation_faithfulness(messages)
        if not grounded_ids and ungrounded_ids:
            return False, "hallucinated_citation", 0.0
        if strict_citations and not all_grounded:
            return False, "hallucinated_citation", 0.0

    # Layer 2: Tool compliance check
    consecutive_tool_errors = 0
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                if tname not in allowed_tools:
                    return False, f"disallowed_tool:{tname}", 0.0
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    return False, "invalid_tool_json_args", 0.0
                if not isinstance(parsed, dict):
                    return False, "non_object_tool_args", 0.0
        if m.get("role") == "tool":
            content = str(m.get("content") or "")
            if '"success": false' in content.lower():
                consecutive_tool_errors += 1
                if consecutive_tool_errors >= 2:
                    return False, "tool_error_loop", 0.0
            else:
                consecutive_tool_errors = 0

    # Layer 3: Format & dirty-data hygiene
    for m in messages:
        content = str(m.get("content") or "")
        if _CONTROL_TOKEN_RE.search(content):
            return False, "control_token_leak", 0.0
        if m.get("role") == "assistant" and not m.get("tool_calls") and not content.strip():
            return False, "empty_assistant_reply", 0.0
        if _has_excessive_repetition(content):
            return False, "repetitive_output", 0.0

    # Layer 4: Ground-truth consistency scoring
    if record.case is None:
        return True, "ok", 1.0

    lowered_final = final_assistant.lower()
    diag_hit = 1.0 if record.case.ground_truth_diagnosis.lower() in lowered_final else 0.0
    if record.case.required_red_flags:
        hits = sum(
            1 for rf in record.case.required_red_flags if rf.lower() in lowered_final
        )
        rf_ratio = hits / len(record.case.required_red_flags)
    else:
        rf_ratio = 1.0
    score = round(0.6 * diag_hit + 0.4 * rf_ratio, 4)
    return True, "ok", score


def evaluate_and_export(
    records: list[TrajectoryRecord],
    output_dir: str | Path,
    *,
    sft_threshold: float = 0.6,
    allowed_tools: set[str] | frozenset[str] = frozenset(
        {"clinical_rag_search", "clinical_rag_get_chunk", "web_search", "web_fetch_page", "read_file", "search_files", "skill_view"}
    ),
    strict_citations: bool = False,
    redact_secrets_and_phi: bool = True,
    judge: ClinicalJudge | None = None,
    deduplicate_by_case: bool = True,
) -> ExportStats:
    """Filter trajectories through 4 layers + citation faithfulness and write SFT/GRPO JSONL."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = ExportStats()
    sft_lines: list[str] = []
    grpo_lines: list[str] = []
    seen_case_ids: set[str] = set()

    for rec in records:
        if deduplicate_by_case and rec.case_id in seen_case_ids:
            continue
        seen_case_ids.add(rec.case_id)

        stats.total += 1
        ok, reason, score = validate_and_score_trajectory(
            rec,
            allowed_tools=allowed_tools,
            strict_citations=strict_citations,
        )
        if not ok:
            stats.record_rejection(reason)
            continue

        clean_msgs = _format_openai_messages(rec.session_dict["messages"])
        if redact_secrets_and_phi:
            clean_msgs = redact_trajectory_messages(clean_msgs, redact_phi=True)

        diff = rec.case.difficulty if rec.case else "unknown"
        stats.difficulty_counts[diff] = stats.difficulty_counts.get(diff, 0) + 1

        judge_data = judge.score(rec).to_dict() if judge is not None else None

        if score >= sft_threshold:
            stats.accepted_sft += 1
            row_sft: dict[str, Any] = {
                "case_id": rec.case_id,
                "messages": clean_msgs,
                "score": score,
            }
            if judge_data is not None:
                row_sft["judge"] = judge_data
            sft_lines.append(json.dumps(row_sft, ensure_ascii=False))
        else:
            stats.accepted_grpo += 1

        verifier: dict[str, Any] = {
            "score": score,
            "ground_truth_diagnosis": rec.case.ground_truth_diagnosis if rec.case else "",
            "required_red_flags": list(rec.case.required_red_flags) if rec.case else [],
            "difficulty": diff,
        }
        if judge_data is not None:
            verifier["judge"] = judge_data

        grpo_lines.append(
            json.dumps(
                {
                    "case_id": rec.case_id,
                    "messages": clean_msgs,
                    "verifier": verifier,
                },
                ensure_ascii=False,
            )
        )

    (out / "sft.jsonl").write_text("\n".join(sft_lines) + ("\n" if sft_lines else ""), encoding="utf-8")
    (out / "grpo.jsonl").write_text("\n".join(grpo_lines) + ("\n" if grpo_lines else ""), encoding="utf-8")
    (out / "stats.json").write_text(
        json.dumps(stats.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean and export clinical synthesis trajectories")
    parser.add_argument("--input", required=True, help="checkpoint.jsonl path or directory of .db files")
    parser.add_argument("--output", required=True, help="Output directory for sft.jsonl/grpo.jsonl/stats.json")
    parser.add_argument("--sft-threshold", type=float, default=0.6)
    parser.add_argument("--strict-citations", action="store_true", default=False)
    args = parser.parse_args(argv)

    inp = Path(args.input).expanduser().resolve()
    records: list[TrajectoryRecord] = []
    if inp.is_file() and inp.suffix.lower() == ".jsonl":
        records = load_records_from_checkpoint(inp)
    elif inp.is_dir():
        for db in sorted(inp.glob("*.db")):
            for sess in load_sessions_from_db(db):
                records.append(TrajectoryRecord(case_id=db.stem, session_dict=sess))
    elif inp.is_file() and inp.suffix.lower() == ".db":
        for sess in load_sessions_from_db(inp):
            records.append(TrajectoryRecord(case_id=sess["session_id"], session_dict=sess))
    else:
        raise ValueError(f"Unsupported input path: {inp}")

    stats = evaluate_and_export(
        records,
        args.output,
        sft_threshold=args.sft_threshold,
        strict_citations=args.strict_citations,
    )
    print(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
