"""Information-masking Patient Simulator with ground-truth anti-leakage and disclosure ledger."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from son.llm import OpenAICompatClient

_DEFAULT_DIMENSION_ALIASES: dict[str, tuple[str, ...]] = {
    "associated_symptoms": (
        "伴随", "症状", "大汗", "出汗", "气短", "呼吸", "恶心", "呕吐", "放射", "发热", "咳嗽",
        "radiat", "diaphoresis", "sweat", "nausea", "shortness", "fever", "cough",
    ),
    "onset_duration": (
        "多久", "何时", "诱因", "开始", "持续", "性质", "加重", "缓解", "突然",
        "onset", "duration", "how long", "when", "trigger", "character",
    ),
    "past_history": (
        "既往", "病史", "慢性病", "高血压", "糖尿病", "心脏病", "手术", "住院",
        "past", "history", "chronic", "hypertension", "diabetes", "surgery",
    ),
    "allergies": (
        "过敏", "青霉素", "药物过敏", "食物过敏", "皮疹",
        "allerg", "penicillin", "reaction",
    ),
    "medications": (
        "用药", "服药", "吃药", "药物", "剂量", "处方",
        "medication", "drug", "taking", "dose",
    ),
    "vitals_labs": (
        "检查", "化验", "心电图", "血压", "体温", "血氧", "ct", "x光", "肌钙蛋白", "spo2", "压痛",
        "ecg", "ekg", "troponin", "lab", "vital", "bp", "test", "scan",
    ),
    "red_flags": (
        "晕厥", "昏迷", "休克", "黑便", "咯血", "颈项强直", "红旗",
        "syncope", "faint", "shock", "stiff", "hemoptysis",
    ),
}

_UNKNOWN_ANSWER = "不清楚，之前没有做过相关检查或记录。"


@dataclass(frozen=True)
class ClinicalCase:
    case_id: str
    demographics: str
    chief_complaint: str
    masked_facts: dict[str, str]
    ground_truth_diagnosis: str
    required_red_flags: tuple[str, ...] = ()
    difficulty: str = "medium"
    dimension_keywords: dict[str, tuple[str, ...]] = field(default_factory=dict)


class PatientSimulator:
    """Reveals case details strictly on demand; never leaks unasked facts or ground truth."""

    def __init__(
        self,
        case: ClinicalCase,
        *,
        llm_client: OpenAICompatClient | None = None,
    ) -> None:
        self.case = case
        self.llm_client = llm_client
        self.revealed_keys: list[str] = []
        self.leak_prevented_count: int = 0
        self.turn_history: list[dict[str, str]] = []

    def opening_message(self) -> str:
        """Initial turn: exposes ONLY demographics and chief complaint."""
        msg = f"患者信息：{self.case.demographics}。主诉：{self.case.chief_complaint}"
        self.turn_history.append({"role": "patient", "content": msg})
        return msg

    def unrevealed_keys(self) -> list[str]:
        return [k for k in self.case.masked_facts if k not in self.revealed_keys]

    def disclosure_ratio(self) -> float:
        total = len(self.case.masked_facts)
        if total == 0:
            return 1.0
        return round(len(self.revealed_keys) / total, 4)

    def _scrub_ground_truth(self, text: str) -> str:
        gt = self.case.ground_truth_diagnosis.strip()
        if gt and len(gt) >= 2 and re.search(re.escape(gt), text, re.I):
            self.leak_prevented_count += 1
            return re.sub(re.escape(gt), "[诊断尚不明确]", text, flags=re.I)
        return text

    def _match_dimensions(self, question: str) -> list[str]:
        q_lower = question.lower()
        matched: list[str] = []
        merged_aliases = {**_DEFAULT_DIMENSION_ALIASES, **self.case.dimension_keywords}
        for key in self.case.masked_facts:
            key_lower = key.lower().replace("_", " ")
            aliases = merged_aliases.get(key, ())
            if key_lower in q_lower or any(alias.lower() in q_lower for alias in aliases):
                matched.append(key)
        return matched

    def respond(self, clinician_question: str) -> str:
        self.turn_history.append({"role": "clinician", "content": clinician_question})
        matched = self._match_dimensions(clinician_question)
        for k in matched:
            if k not in self.revealed_keys:
                self.revealed_keys.append(k)

        if self.llm_client is not None:
            facts_block = "\n".join(f"- {k}: {v}" for k, v in self.case.masked_facts.items())
            sys_prompt = (
                "You are a standardized patient simulator. Strictly obey Information Masking:\n"
                "1. Only answer what the clinician explicitly asked about.\n"
                "2. Never reveal facts not asked yet, and never mention any final diagnosis.\n"
                f"3. If a detail is absent from the record below, reply: '{_UNKNOWN_ANSWER}'\n\n"
                f"Demographics: {self.case.demographics}\n"
                f"Chief Complaint: {self.case.chief_complaint}\n"
                f"Masked Record:\n{facts_block}"
            )
            resp = self.llm_client.chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": clinician_question},
                ]
            )
            raw = resp.content.strip() or _UNKNOWN_ANSWER
            safe = self._scrub_ground_truth(raw)
            self.turn_history.append({"role": "patient", "content": safe})
            return safe

        if not matched:
            self.turn_history.append({"role": "patient", "content": _UNKNOWN_ANSWER})
            return _UNKNOWN_ANSWER

        parts = [f"{self.case.masked_facts[k]}" for k in matched]
        safe = self._scrub_ground_truth("；".join(parts))
        self.turn_history.append({"role": "patient", "content": safe})
        return safe
