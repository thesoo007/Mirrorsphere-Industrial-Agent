"""
数据库客户端（SQLAlchemy + 14 张表）
计划 §6：Agent 作为任务数据和策略数据的唯一业务入口
"""

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from src.database.teammate_models.base import Base
from src.database.teammate_models.runtime import (
    TaskRun, TaskStep, ExecutionLog, ReflectionRecord,
)

# 降级日志路径
FALLBACK_LOG = os.path.join(os.path.dirname(__file__), "..", "..", "data", "db_fallback.jsonl")

_engine = None
_SessionLocal = None
_db_initialized = False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def get_session() -> Session:
    """获取数据库会话"""
    global _SessionLocal
    if _SessionLocal is None:
        raise RuntimeError("数据库未初始化，请先调用 init_db()")
    return _SessionLocal()


def init_db(db_url: str | None = None) -> None:
    """
    初始化数据库连接（计划 §6）
    默认使用 SQLite in-memory（联调模式），通过 DATABASE_URL 环境变量切换 PostgreSQL
    """
    global _engine, _SessionLocal, _db_initialized

    if _db_initialized:
        return

    if db_url is None:
        db_url = os.getenv("DATABASE_URL", "sqlite:///:memory:")

    connect_args = {}
    pool_args = {}
    if "sqlite" in db_url:
        connect_args = {"check_same_thread": False}
        # SQLite in-memory 需 StaticPool 让所有连接共享同一内存库
        from sqlalchemy.pool import StaticPool
        pool_args = {"poolclass": StaticPool}

    _engine = create_engine(db_url, connect_args=connect_args, **pool_args)
    _SessionLocal = sessionmaker(bind=_engine)

    # 创建所有表（幂等）
    # 创建所有表（TaskRun/TaskStep/ExecutionLog/ReflectionRecord 已通过顶
    # 部 from src.database.teammate_models.runtime import 注册到 Base.metadata）
    Base.metadata.create_all(_engine)
    _db_initialized = True
    print(f"[DB] 数据库初始化完成: {db_url[:50]}...")


def _safe_write(operation_name: str, func, *args, **kwargs) -> bool:
    """安全写入：失败时写降级日志，不抛异常"""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        entry = {
            "operation": operation_name,
            "args": [str(a)[:200] for a in args],
            "error": str(e),
            "fallback_at": _now(),
        }
        os.makedirs(os.path.dirname(FALLBACK_LOG), exist_ok=True)
        with open(FALLBACK_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return False


# ═══════════════ task_run → 对齐 TaskRun 模型 ═══════════════

def create_task_run(
    run_id: str,
    instruction_text: str = "",
    intent: str = "",
    agent_id: str = "agent-default",
) -> Optional[str]:
    """创建任务运行实例（对应 task_run 表）"""
    session = get_session()

    def _do():
        run = TaskRun(
            run_id=run_id,
            instruction_text=instruction_text,
            intent=intent,
            status="running",
            started_at=datetime.utcnow(),
            agent_id=agent_id,
        )
        session.add(run)
        session.commit()
        return run_id

    return _safe_write("create_task_run", _do) or run_id


def update_task_run(
    run_id: str,
    status: str = "done",
    failures: int = 0,
) -> bool:
    """更新任务状态（对应 task_run 表）"""
    session = get_session()

    def _do():
        run = session.query(TaskRun).filter_by(run_id=run_id).first()
        if run:
            run.status = status
            run.ended_at = datetime.utcnow()
            session.commit()
        return True

    return _safe_write("update_task_run", _do)


# ═══════════════ task_step → 对齐 TaskStep 模型 ═══════════════

def create_task_step(
    run_id: str,
    step_id: str,
    action_type: str,
    seq: int = 1,
    target_part_id: str = "",
    target_slot: dict = None,
    posture_req: str = "normal",
) -> Optional[str]:
    """创建任务步骤（对应 task_step 表，字段名对齐 action_type/seq）"""
    session = get_session()

    def _do():
        step = TaskStep(
            step_id=step_id,
            run_id=run_id,
            seq=seq,
            action_type=action_type,
            target_part_id=target_part_id or None,
            target_slot=json.dumps(target_slot) if target_slot else None,
            posture_req=posture_req,
            status="pending",
        )
        session.add(step)
        session.commit()
        return step_id

    step_id = step_id or _new_id("step")
    return _safe_write("create_task_step", _do) or step_id


def update_task_step(
    step_id: str,
    status: str,
    error_code: str = "",
) -> bool:
    """更新步骤状态（对应 task_step 表）"""
    session = get_session()

    def _do():
        step = session.query(TaskStep).filter_by(step_id=step_id).first()
        if step:
            step.status = status
            session.commit()
        return True

    return _safe_write("update_task_step", _do)


# ═══════════════ execution_log → 对齐 ExecutionLog 模型 ═══════════════

def create_execution_log(
    step_id: str,
    action_cmd: dict,
    result_status: str,
    error_code: str = "",
    duration_ms: int = 0,
) -> bool:
    """写入执行日志（对应 execution_log 表）"""
    session = get_session()

    def _do():
        log = ExecutionLog(
            log_id=_new_id("log"),
            step_id=step_id,
            action_cmd=json.dumps(action_cmd, ensure_ascii=False),
            result_status=result_status,
            error_code=error_code or None,
            duration_ms=duration_ms or None,
        )
        session.add(log)
        session.commit()
        return True

    return _safe_write("create_execution_log", _do)


# ═══════════════ reflection_record → 对齐 ReflectionRecord 模型 ═══════════════

def create_reflection_record(
    step_id: str,
    trigger_reason: str,
    llm_input: dict,
    corrected_plan: list[dict],
    accepted: bool = True,
) -> bool:
    """写入反思记录（对应 reflection_record 表）"""
    session = get_session()

    def _do():
        record = ReflectionRecord(
            refl_id=_new_id("refl"),
            step_id=step_id,
            trigger_reason=trigger_reason,
            llm_input=json.dumps(llm_input, ensure_ascii=False),
            corrected_plan=json.dumps(corrected_plan, ensure_ascii=False),
            accepted=accepted,
        )
        session.add(record)
        session.commit()
        return True

    return _safe_write("create_reflection_record", _do)