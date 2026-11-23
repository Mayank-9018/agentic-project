"""Storage management for SQLite checkpoints, historical cases, and human feedback."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HistoricalCaseRecord(BaseModel):
    """Historical disruption incident and approved resolution."""
    case_id: str
    scenario: str
    disruptions: List[Dict[str, Any]]
    actions_taken: List[str]
    initial_kpis: Dict[str, Any]
    revised_kpis: Dict[str, Any]
    human_feedback: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class WorkflowStorageManager:
    """Manages local SQLite database for LangGraph state persistence and audit storage."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Historical resolution cases table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS historical_cases (
                    case_id TEXT PRIMARY KEY,
                    scenario TEXT NOT NULL,
                    disruptions_json TEXT NOT NULL,
                    actions_json TEXT NOT NULL,
                    initial_kpis_json TEXT NOT NULL,
                    revised_kpis_json TEXT NOT NULL,
                    human_feedback TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            # Workflow audit logs table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_audit_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_historical_case(self, record: HistoricalCaseRecord) -> None:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO historical_cases (
                    case_id, scenario, disruptions_json, actions_json,
                    initial_kpis_json, revised_kpis_json, human_feedback, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.case_id,
                    record.scenario,
                    json.dumps(record.disruptions),
                    json.dumps(record.actions_taken),
                    json.dumps(record.initial_kpis),
                    json.dumps(record.revised_kpis),
                    record.human_feedback,
                    record.created_at,
                ),
            )
            conn.commit()

    def log_workflow_stage(
        self, case_id: str, stage: str, status: str, details: Dict[str, Any]
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO workflow_audit_logs (case_id, stage, status, details_json, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    stage,
                    status,
                    json.dumps(details),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()

    def get_audit_logs(self, case_id: str) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT stage, status, details_json, timestamp FROM workflow_audit_logs WHERE case_id = ? ORDER BY log_id ASC",
                (case_id,),
            )
            return [
                {
                    "stage": row[0],
                    "status": row[1],
                    "details": json.loads(row[2]),
                    "timestamp": row[3],
                }
                for row in cursor.fetchall()
            ]
