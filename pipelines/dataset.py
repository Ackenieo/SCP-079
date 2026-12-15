"""Clinical case dataset loader (native & MedCaseReasoning schemas), deduplication, and sharding."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pipelines.patient_simulator import ClinicalCase

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？.!?])\s*")


def _partition_medcase_presentation(presentation: str) -> tuple[str, dict[str, str]]:
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(presentation.strip()) if s.strip()]
    if not sentences:
        return presentation.strip(), {}
    chief = sentences[0]
    masked: dict[str, str] = {}
    buckets: dict[str, list[str]] = {
        "associated_symptoms": [],
        "past_history": [],
        "allergies": [],
        "medications": [],
        "vitals_labs": [],
        "additional_details": [],
    }
    for sent in sentences[1:]:
        low = sent.lower()
        if any(k in low for k in ("allerg", "过敏", "rash", "皮疹")):
            buckets["allergies"].append(sent)
        elif any(k in low for k in ("medic", "taking", "dose", "mg", "用药", "服药")):
            buckets["medications"].append(sent)
        elif any(k in low for k in ("history", "past", "hypertension", "diabetes", "既往", "病史")):
            buckets["past_history"].append(sent)
        elif any(k in low for k in ("bp", "hr", "temp", "ecg", "ct", "lab", "troponin", "血压", "体温", "检查", "心电图")):
            buckets["vitals_labs"].append(sent)
        elif any(k in low for k in ("pain", "fever", "nausea", "sweat", "cough", "痛", "发热", "大汗", "恶心", "伴")):
            buckets["associated_symptoms"].append(sent)
        else:
            buckets["additional_details"].append(sent)

    for k, parts in buckets.items():
        if parts:
            masked[k] = " ".join(parts)
    if not masked and len(sentences) > 1:
        masked["additional_details"] = " ".join(sentences[1:])
    return chief, masked


def case_from_record(row: dict[str, Any], index: int = 0) -> ClinicalCase:
    """Convert either native ClinicalCase JSON or MedCaseReasoning-style dict into ClinicalCase."""
    cid = str(row.get("case_id") or row.get("id") or f"case_{index:05d}")
    if "masked_facts" in row and isinstance(row["masked_facts"], dict):
        return ClinicalCase(
            case_id=cid,
            demographics=str(row.get("demographics") or "成人患者"),
            chief_complaint=str(row.get("chief_complaint") or ""),
            masked_facts={str(k): str(v) for k, v in row["masked_facts"].items()},
            ground_truth_diagnosis=str(
                row.get("ground_truth_diagnosis") or row.get("final_diagnosis") or ""
            ),
            required_red_flags=tuple(str(x) for x in (row.get("required_red_flags") or ())),
            difficulty=str(row.get("difficulty") or "medium"),
        )

    presentation = str(row.get("case_presentation") or row.get("presentation") or "")
    chief, masked = _partition_medcase_presentation(presentation)
    age = row.get("age")
    sex = row.get("sex") or row.get("gender")
    demo = str(row.get("demographics") or "").strip()
    if not demo:
        demo_parts = [str(p) for p in (age, sex) if p]
        demo = " ".join(demo_parts) if demo_parts else "成人患者"

    return ClinicalCase(
        case_id=cid,
        demographics=demo,
        chief_complaint=str(row.get("chief_complaint") or chief),
        masked_facts=masked,
        ground_truth_diagnosis=str(
            row.get("final_diagnosis") or row.get("diagnosis") or row.get("ground_truth_diagnosis") or ""
        ),
        required_red_flags=tuple(str(x) for x in (row.get("red_flags") or row.get("required_red_flags") or ())),
        difficulty=str(row.get("difficulty") or "medium"),
    )


def load_cases_jsonl(
    path: str | Path,
    *,
    shard_index: int = 0,
    num_shards: int = 1,
    deduplicate: bool = True,
) -> list[ClinicalCase]:
    """Load ClinicalCases from JSONL with optional deduplication and deterministic sharding."""
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"Invalid shard ({shard_index}/{num_shards})")
    p = Path(path).expanduser().resolve()
    cases: list[ClinicalCase] = []
    seen_ids: set[str] = set()

    for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        case = case_from_record(row, index=idx)
        if deduplicate and case.case_id in seen_ids:
            continue
        seen_ids.add(case.case_id)
        cases.append(case)

    if num_shards == 1:
        return cases
    return [c for i, c in enumerate(cases) if (i % num_shards) == shard_index]
