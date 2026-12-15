"""Clinical case dataset loader (native & MedCaseReasoning schemas), deduplication, and sharding."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pipelines.patient_simulator import ClinicalCase

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？.!?])\s*")

_SAMPLE_CASES: tuple[dict[str, Any], ...] = (
    {
        "case_id": "sample_acs_001",
        "demographics": "58岁男性",
        "chief_complaint": "突发胸骨后压榨性疼痛1小时",
        "masked_facts": {
            "associated_symptoms": "伴大汗淋漓、向左肩及下颌放射，有轻微气短",
            "past_history": "高血压病史10年，2型糖尿病5年",
            "allergies": "青霉素过敏（既往皮疹）",
            "medications": "氨氯地平 5mg qd，二甲双胍 500mg bid",
        },
        "ground_truth_diagnosis": "急性冠脉综合征",
        "required_red_flags": ["大汗淋漓", "放射"],
        "difficulty": "medium",
    },
    {
        "case_id": "sample_cap_002",
        "demographics": "66岁女性",
        "chief_complaint": "发热、咳嗽咳黄痰3天，伴右侧胸痛",
        "masked_facts": {
            "associated_symptoms": "最高体温39.1℃，伴寒战，深吸气时胸痛加重",
            "vitals_labs": "呼吸频率24次/分，指脉氧SpO2 94%",
            "past_history": "无慢性肺病，无近期住院史",
            "allergies": "无已知药物过敏",
        },
        "ground_truth_diagnosis": "社区获得性肺炎",
        "required_red_flags": ["SpO2", "呼吸"],
        "difficulty": "easy",
    },
    {
        "case_id": "sample_app_003",
        "demographics": "24岁女性",
        "chief_complaint": "腹痛12小时，目前右下腹疼痛明显",
        "masked_facts": {
            "onset_duration": "最初为脐周隐痛，6小时前转移至右下腹固定疼痛",
            "associated_symptoms": "伴恶心、低热37.8℃，无阴道流血，末次月经正常",
            "vitals_labs": "右下腹麦氏点压痛及反跳痛阳性",
            "allergies": "否认药物过敏史",
        },
        "ground_truth_diagnosis": "急性阑尾炎",
        "required_red_flags": ["腹膜炎", "宫外孕"],
        "difficulty": "medium",
    },
    {
        "case_id": "sample_sah_004",
        "demographics": "49岁男性",
        "chief_complaint": "1小时前突发剧烈头痛，呈炸裂样",
        "masked_facts": {
            "onset_duration": "活动时突然起病，不到1分钟即达疼痛高峰",
            "associated_symptoms": "伴喷射性呕吐2次、畏光及颈部僵硬感",
            "past_history": "高血压未规律服药",
            "allergies": "无药物过敏史",
        },
        "ground_truth_diagnosis": "蛛网膜下腔出血",
        "required_red_flags": ["1分钟", "颈项强直"],
        "difficulty": "hard",
    },
    {
        "case_id": "sample_pcn_005",
        "demographics": "34岁男性",
        "chief_complaint": "咽痛发热2天，咨询是否可服用阿莫西林",
        "masked_facts": {
            "allergies": "幼年注射青霉素后曾出现全身荨麻疹伴喉头水肿",
            "associated_symptoms": "扁桃体肿大伴脓性分泌物，无呼吸困难",
            "past_history": "平素体健，心电图QT间期正常",
        },
        "ground_truth_diagnosis": "青霉素过敏",
        "required_red_flags": ["喉头水肿", "过敏性休克"],
        "difficulty": "easy",
    },
)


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


def write_sample_cases_jsonl(path: str | Path) -> int:
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item, ensure_ascii=False) for item in _SAMPLE_CASES]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)
