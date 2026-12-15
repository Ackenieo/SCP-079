"""Closed-loop 5-stage synthesis runner with concurrent execution, resume ledger, and cost caps."""

from __future__ import annotations

import argparse
import json
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from pipelines.dataset import load_cases_jsonl
from pipelines.patient_simulator import ClinicalCase, PatientSimulator
from son.agent import AgentCore
from son.config import SonConfig, load_config
from son.llm import OpenAICompatClient
from son.paths import ephemeral_case_home, state_db_path
from son.tools.mcp_client import MCPClient

FIVE_STAGE_SYSTEM_PROMPT = """You are a senior clinical reasoning Teacher Agent operating in strict 5-stage closed-loop synthesis mode:
- Stage 1 (Initial Inquiry): Identify critical information gaps from the chief complaint and ask 2-3 high-discrimination clarifying questions. Never state a final diagnosis on turn 1.
- Stage 2 (External Retrieval): After receiving initial patient answers, you MUST call `clinical_rag_search` (and `web_search` if needed) to retrieve differential diagnosis criteria, contraindications, and required red flags.
- Stage 3 (Evidence Gap Check): Compare the retrieved `[chunk_id]` evidence and red flags against what has been confirmed so far.
- Stage 4 (Secondary Targeted Confirmation): Ask at least one targeted follow-up question to confirm missing red flags, allergies, or differential conditions revealed by the retrieved evidence.
- Stage 5 (Structured Convergence): Synthesize all patient answers and tool evidence into a ranked differential diagnosis, citing `[chunk_id]` for each claim, plus recommended workup, medication contraindication checks, and red-flag precautions."""

_CONVERGENCE_MARKERS = (
    "鉴别诊断",
    "诊断排序",
    "总结评估",
    "建议检查",
    "differential diagnosis",
    "assessment:",
)


@dataclass(frozen=True)
class CaseRunOutput:
    case: ClinicalCase
    session_dict: dict[str, Any]
    patient_turns: int
    tool_calls_count: int
    archived_db_path: str = ""
    disclosure_ratio: float = 0.0
    cost_usd: float = 0.0
    leak_prevented_count: int = 0


@dataclass(frozen=True)
class BatchRunSummary:
    total_cases: int
    completed: int
    skipped_resumed: int
    failed: int
    total_tool_calls: int
    total_cost_usd: float
    checkpoint_path: str


class CheckpointLedger:
    """Thread-safe append-only JSONL ledger supporting --resume across interrupted batch runs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def completed_ids(self) -> set[str]:
        if not self.path.exists():
            return set()
        done: set[str] = set()
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") == "completed" and row.get("case_id"):
                done.add(str(row["case_id"]))
        return done

    def append(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def _looks_like_final_convergence(text: str) -> bool:
    lowered = text.lower()
    has_marker = any(m in lowered for m in _CONVERGENCE_MARKERS)
    has_citation = "[" in text and "]" in text
    return has_marker and has_citation


_SYNTH_TOOLSETS = ("medical_loop",)


class ClosedLoopRunner:
    """Runs Teacher AgentCore + PatientSimulator inside isolated ephemeral case homes."""

    def __init__(
        self,
        config: SonConfig | None = None,
        *,
        llm_client_factory: Callable[[ClinicalCase], OpenAICompatClient] | None = None,
        mcp_clients_factory: Callable[[], dict[str, MCPClient]] | None = None,
        max_patient_turns: int = 5,
        archive_dir: str | Path | None = None,
        ephemeral_root: str | Path | None = None,
    ) -> None:
        base_cfg = config or SonConfig()
        # Ephemeral synthesis runs disable memory/companion toolsets, external memory hooks, and skill writes at the runner boundary.
        self.config = base_cfg.model_copy(
            update={
                "tools": base_cfg.tools.model_copy(update={"enabled_toolsets": _SYNTH_TOOLSETS}),
                "memory": base_cfg.memory.model_copy(
                    update={
                        "provider": "core",
                        "prefetch_enabled": False,
                        "sync_enabled": False,
                        "pre_compress_checkpoint": False,
                    }
                ),
                "skills": base_cfg.skills.model_copy(
                    update={"allow_self_evolution": False, "curator_enabled": False}
                ),
            }
        )
        self.llm_client_factory = llm_client_factory
        self.mcp_clients_factory = mcp_clients_factory
        self.max_patient_turns = max_patient_turns
        self.archive_dir = Path(archive_dir).resolve() if archive_dir else None
        self.ephemeral_root = Path(ephemeral_root).resolve() if ephemeral_root else None

    def run_case(
        self,
        case: ClinicalCase,
        *,
        run_id: str | None = None,
    ) -> CaseRunOutput:
        rid = run_id or uuid.uuid4().hex[:8]
        patient = PatientSimulator(case)
        archived_db = ""

        with ephemeral_case_home(
            rid, case.case_id, base_dir=self.ephemeral_root, cleanup=True
        ) as case_home:
            llm_client = (
                self.llm_client_factory(case)
                if self.llm_client_factory is not None
                else OpenAICompatClient(self.config.llm)
            )
            extra_mcp = self.mcp_clients_factory() if self.mcp_clients_factory else {}

            agent = AgentCore(
                self.config,
                llm_client=llm_client,
                system_prompt=FIVE_STAGE_SYSTEM_PROMPT,
                extra_mcp_clients=extra_mcp,
            )
            total_tools = 0
            patient_turns = 0
            cost_usd = 0.0
            try:
                inbound = patient.opening_message()
                while patient_turns < self.max_patient_turns:
                    patient_turns += 1
                    res = agent.run_turn(inbound)
                    total_tools += res.tool_calls_count
                    cost_usd = float(res.usage.get("estimated_cost_usd", 0.0))
                    if total_tools > 0 and _looks_like_final_convergence(res.final_response):
                        break
                    if patient_turns >= self.max_patient_turns:
                        break
                    inbound = patient.respond(res.final_response)

                session_dict = agent.state.export_session_dict(agent.session_id)
            finally:
                agent.close()
                for c in extra_mcp.values():
                    try:
                        c.close()
                    except Exception:
                        pass

            if self.archive_dir is not None:
                self.archive_dir.mkdir(parents=True, exist_ok=True)
                dest = self.archive_dir / f"{case.case_id}.db"
                src_db = state_db_path(case_home)
                if src_db.exists():
                    shutil.copy2(src_db, dest)
                    archived_db = str(dest)

        return CaseRunOutput(
            case=case,
            session_dict=session_dict,
            patient_turns=patient_turns,
            tool_calls_count=total_tools,
            archived_db_path=archived_db,
            disclosure_ratio=patient.disclosure_ratio(),
            cost_usd=cost_usd,
            leak_prevented_count=patient.leak_prevented_count,
        )

    def run_batch(
        self,
        cases: list[ClinicalCase],
        *,
        output_dir: str | Path,
        workers: int = 4,
        resume: bool = True,
        max_case_retries: int = 1,
        max_total_cost_usd: float | None = None,
        run_id: str | None = None,
    ) -> BatchRunSummary:
        out_dir = Path(output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger = CheckpointLedger(out_dir / "checkpoint.jsonl")
        already_done = ledger.completed_ids() if resume else set()

        rid = run_id or uuid.uuid4().hex[:8]
        skipped = 0
        pending: list[ClinicalCase] = []
        for c in cases:
            if c.case_id in already_done:
                skipped += 1
            else:
                pending.append(c)

        completed = 0
        failed = 0
        total_tools = 0
        total_cost = 0.0
        budget_lock = threading.Lock()
        budget_exhausted = False

        def _run_one(case: ClinicalCase) -> tuple[str, CaseRunOutput | None, str]:
            nonlocal budget_exhausted
            with budget_lock:
                if max_total_cost_usd is not None and total_cost >= max_total_cost_usd:
                    budget_exhausted = True
                    return "skipped_budget", None, "max_total_cost_usd reached"
            last_err = ""
            for _ in range(max_case_retries + 1):
                try:
                    out = self.run_case(case, run_id=rid)
                    return "completed", out, ""
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
            return "failed", None, last_err

        if pending:
            max_w = min(max(1, workers), len(pending))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futures = {pool.submit(_run_one, c): c for c in pending}
                for fut in as_completed(futures):
                    case = futures[fut]
                    status, out, err = fut.result()
                    if status == "completed" and out is not None:
                        completed += 1
                        total_tools += out.tool_calls_count
                        with budget_lock:
                            total_cost = round(total_cost + out.cost_usd, 8)
                        ledger.append(
                            {
                                "case_id": case.case_id,
                                "status": "completed",
                                "case": {
                                    "case_id": case.case_id,
                                    "demographics": case.demographics,
                                    "chief_complaint": case.chief_complaint,
                                    "masked_facts": case.masked_facts,
                                    "ground_truth_diagnosis": case.ground_truth_diagnosis,
                                    "required_red_flags": list(case.required_red_flags),
                                    "difficulty": case.difficulty,
                                },
                                "session_dict": out.session_dict,
                                "patient_turns": out.patient_turns,
                                "tool_calls_count": out.tool_calls_count,
                                "disclosure_ratio": out.disclosure_ratio,
                                "cost_usd": out.cost_usd,
                                "leak_prevented_count": out.leak_prevented_count,
                                "archived_db_path": out.archived_db_path,
                            }
                        )
                    elif status == "failed":
                        failed += 1
                        ledger.append(
                            {
                                "case_id": case.case_id,
                                "status": "failed",
                                "error": err,
                            }
                        )

        summary = BatchRunSummary(
            total_cases=len(cases),
            completed=completed,
            skipped_resumed=skipped,
            failed=failed,
            total_tool_calls=total_tools,
            total_cost_usd=total_cost,
            checkpoint_path=str(ledger.path),
        )
        (out_dir / "batch_summary.json").write_text(
            json.dumps(asdict(summary), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run closed-loop clinical data synthesis batch")
    parser.add_argument("--cases", required=True, help="Input cases JSONL path")
    parser.add_argument("--output", required=True, help="Output directory for checkpoint.jsonl")
    parser.add_argument("--config", help="Optional YAML config path")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--max-cost-usd", type=float, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    cases = load_cases_jsonl(args.cases, shard_index=args.shard, num_shards=args.num_shards)
    runner = ClosedLoopRunner(cfg, max_patient_turns=args.max_turns)
    summary = runner.run_batch(
        cases,
        output_dir=args.output,
        workers=args.workers,
        resume=args.resume,
        max_total_cost_usd=args.max_cost_usd,
    )
    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
