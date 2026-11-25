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
            # Milestone 6 Approval Records table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS approval_records (
                    investigation_id TEXT PRIMARY KEY,
                    schedule_id TEXT NOT NULL,
                    disruption_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    kpis_json TEXT NOT NULL,
                    validation_summary_json TEXT NOT NULL,
                    candidate_history_json TEXT,
                    approver TEXT,
                    comments TEXT,
                    reason TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record_pending_approval(
        self,
        investigation_id: str,
        schedule_id: str,
        disruption_id: str,
        kpis: Dict[str, Any],
        validation_report: Dict[str, Any],
        candidate_history: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Register or update a pending approval request in SQLite."""
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO approval_records (
                    investigation_id, schedule_id, disruption_id, status,
                    kpis_json, validation_summary_json, candidate_history_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, 'PENDING_APPROVAL', ?, ?, ?, ?, ?)
                ON CONFLICT(investigation_id) DO UPDATE SET
                    schedule_id=excluded.schedule_id,
                    status='PENDING_APPROVAL',
                    kpis_json=excluded.kpis_json,
                    validation_summary_json=excluded.validation_summary_json,
                    candidate_history_json=excluded.candidate_history_json,
                    updated_at=excluded.updated_at
                """,
                (
                    investigation_id,
                    schedule_id,
                    disruption_id,
                    json.dumps(kpis),
                    json.dumps(validation_report),
                    json.dumps(candidate_history or []),
                    now,
                    now,
                ),
            )
            conn.commit()

    def record_approval_decision(
        self,
        investigation_id: str,
        status: str,
        approver: str,
        comments: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> None:
        """Update an approval record with formal decision outcome."""
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE approval_records
                SET status = ?, approver = ?, comments = ?, reason = ?, updated_at = ?
                WHERE investigation_id = ?
                """,
                (status, approver, comments, reason, now, investigation_id),
            )
            conn.commit()

    def get_approval_record(self, investigation_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve approval details for a specific investigation."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT investigation_id, schedule_id, disruption_id, status,
                       kpis_json, validation_summary_json, candidate_history_json,
                       approver, comments, reason, created_at, updated_at
                FROM approval_records
                WHERE investigation_id = ?
                """,
                (investigation_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return {
                "investigation_id": row[0],
                "schedule_id": row[1],
                "disruption_id": row[2],
                "status": row[3],
                "kpis": json.loads(row[4]),
                "validation_summary": json.loads(row[5]),
                "candidate_history": json.loads(row[6]) if row[6] else [],
                "approver": row[7],
                "comments": row[8],
                "reason": row[9],
                "created_at": row[10],
                "updated_at": row[11],
            }

    def list_pending_approvals(self) -> List[Dict[str, Any]]:
        """List all investigations currently awaiting human planner approval."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT investigation_id, schedule_id, disruption_id, status,
                       kpis_json, validation_summary_json, created_at, updated_at
                FROM approval_records
                WHERE status = 'PENDING_APPROVAL'
                ORDER BY updated_at DESC
                """
            )
            rows = cursor.fetchall()
            return [
                {
                    "investigation_id": r[0],
                    "schedule_id": r[1],
                    "disruption_id": r[2],
                    "status": r[3],
                    "kpis": json.loads(r[4]),
                    "validation_summary": json.loads(r[5]),
                    "created_at": r[6],
                    "updated_at": r[7],
                }
                for r in rows
            ]

    def list_all_approval_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List all approval/planning records ordered by most recently updated."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT investigation_id, schedule_id, disruption_id, status,
                       kpis_json, validation_summary_json, approver, comments, reason,
                       created_at, updated_at
                FROM approval_records
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()
            return [
                {
                    "investigation_id": r[0],
                    "schedule_id": r[1],
                    "disruption_id": r[2],
                    "status": r[3],
                    "kpis": json.loads(r[4]),
                    "validation_summary": json.loads(r[5]),
                    "approver": r[6],
                    "comments": r[7],
                    "reason": r[8],
                    "created_at": r[9],
                    "updated_at": r[10],
                }
                for r in rows
            ]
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

    def list_recent_audit_logs(
        self,
        case_id: Optional[str] = None,
        stage: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """Query detailed workflow audit logs across runs, optionally filtered by case_id or stage."""
        query = "SELECT log_id, case_id, stage, status, details_json, timestamp FROM workflow_audit_logs WHERE 1=1"
        params: List[Any] = []
        if case_id:
            query += " AND case_id = ?"
            params.append(case_id)
        if stage:
            query += " AND stage = ?"
            params.append(stage)
        query += " ORDER BY log_id DESC LIMIT ?"
        params.append(limit)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(query, tuple(params))
            return [
                {
                    "log_id": row[0],
                    "case_id": row[1],
                    "stage": row[2],
                    "status": row[3],
                    "details": json.loads(row[4]),
                    "timestamp": row[5],
                }
                for row in cursor.fetchall()
            ]
