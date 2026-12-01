from datetime import datetime
from sqlalchemy import String, Integer, DateTime, ForeignKey, JSON
from sqlalchemy.orm import Mapped, mapped_column
from .base import Base, TimestampMixin

class TaskRun(Base, TimestampMixin):
    __tablename__ = "task_run"
    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    instruction_text: Mapped[str] = mapped_column(String(256))
    intent: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="running")
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime)
    agent_id: Mapped[str | None] = mapped_column(String(32))

class TaskStep(Base, TimestampMixin):
    __tablename__ = "task_step"
    step_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("task_run.run_id"), nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    action_type: Mapped[str] = mapped_column(String(16), nullable=False)
    target_part_id: Mapped[str | None] = mapped_column(String(32))
    target_slot: Mapped[dict | None] = mapped_column(JSON)
    posture_req: Mapped[str] = mapped_column(String(16), default="normal")
    status: Mapped[str] = mapped_column(String(16), default="pending")
    claimed_by: Mapped[str | None] = mapped_column(String(32))

class PerceptionSnapshot(Base, TimestampMixin):
    __tablename__ = "perception_snapshot"
    snap_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("task_run.run_id"))
    zone: Mapped[str] = mapped_column(String(32))
    detected: Mapped[dict] = mapped_column(JSON)
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)

class ExecutionLog(Base, TimestampMixin):
    __tablename__ = "execution_log"
    log_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    step_id: Mapped[str] = mapped_column(ForeignKey("task_step.step_id"), nullable=False)
    action_cmd: Mapped[dict] = mapped_column(JSON)
    result_status: Mapped[str] = mapped_column(String(16))
    error_code: Mapped[str | None] = mapped_column(String(64))
    duration_ms: Mapped[int | None] = mapped_column(Integer)

class ReflectionRecord(Base, TimestampMixin):
    __tablename__ = "reflection_record"
    refl_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    step_id: Mapped[str] = mapped_column(ForeignKey("task_step.step_id"), nullable=False)
    trigger_reason: Mapped[str] = mapped_column(String(64))
    llm_input: Mapped[dict] = mapped_column(JSON)
    corrected_plan: Mapped[dict] = mapped_column(JSON)
    accepted: Mapped[bool] = mapped_column(default=False)
