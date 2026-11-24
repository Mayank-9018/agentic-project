# Milestone 6: APS Integration, Independent Validation, and Human Approval Workflow

## 1. Overview and Architecture

Milestone 6 connects the autonomous LangGraph investigation workflow developed in Milestone 5 with the deterministic scheduling engine (`DummyAPSAdapter`), the deterministic schedule validator (`IndependentScheduleValidator`), and a persistent human approval governance mechanism.

The system adheres strictly to the core design principles:
- **Single-Agent LangGraph Topology**: The AI agent investigates disruptions, reasons about root causes, and prepares an advisory proposal. It delegates physical scheduling to the APS and audit checking to the validator.
- **The APS is the Scheduling Engine**: Rescheduling operations are strictly performed by `DummyAPSAdapter`. The agent does not synthesize schedules directly.
- **Deterministic Independent Validation**: Every candidate schedule must pass rigorous validation rules (machine eligibility, timeline collisions, sequence precedence, non-working shift calendar) before entering the approval queue.
- **Human Approval Checkpoint**: The agent **never** modifies production schedules autonomously. Validated candidate schedules are registered in SQLite and the workflow persistently pauses until an authorized human production planner explicitly approves or rejects the schedule.
- **Controlled Revision Loop**: If a planner rejects a proposal, the rejection feedback is recorded, the candidate is archived into historical logs, and a bounded revision cycle generates an adjusted proposal.
- **Strictly Simulated Planning**: All operations exist within the simulated make-to-stock electrical manufacturing environment (`IN-ELEC-01`). No live equipment or shop-floor execution APIs are invoked.

---

## 2. End-to-End Workflow Stages

```mermaid
flowchart TD
    START([Disruption Detected]) --> INV[investigate_disruption]
    INV --> PROP[prepare_aps_proposal]
    PROP --> APS[run_aps]
    APS --> VAL[validate_schedule]
    VAL --> HVAL{handle_validation_result}
    
    HVAL -->|Valid| PAUSE[human_approval Checkpoint]
    HVAL -->|Invalid & Retries Left| APS
    HVAL -->|Invalid & Retries Exhausted| VFAIL[VALIDATION_FAILED]
    
    PAUSE -->|Awaiting Human Input| HALT([Persist Checkpoint & Halt])
    HALT -.->|CLI Approve / Reject| HDEC[handle_approval_decision]
    
    HDEC -->|Approved| FIN[finalize_decision: COMPLETED_APPROVED]
    HDEC -->|Rejected & Revisions Left| APS
    HDEC -->|Rejected & Max Revisions Reached| RFIN[finalize_decision: COMPLETED_REJECTED]
    
    FIN --> END([End of Workflow])
    RFIN --> END
    VFAIL --> END
```

### Stage Details

1. **`investigate_disruption` & `prepare_aps_proposal`**:
   - Gathers verifiable evidence from operational CSV tools, the NetworkX Knowledge Graph, and ChromaDB procedural RAG.
   - Formulates a structured `APSPlanProposal` specifying affected resources, impacted orders, and recommended dispatch rule (`Forward ASAP`, `Minimize Setups`, or `Backward from Due Date`).

2. **`run_aps`**:
   - Converts the proposal into a validated `APSInput` payload.
   - Invokes `DummyAPSAdapter.schedule(aps_input)`.
   - Records execution duration in milliseconds and calculates schedule KPIs (on-time orders, late orders, changeover hours, total load, utilization).
   - Assigns a versioned candidate identifier: `sched-<investigation_id>-v<version>`.

3. **`validate_schedule`**:
   - Audits all scheduled operations against factory physics via `IndependentScheduleValidator`:
     - **Machine Eligibility**: Operation assigned only to eligible machines for its stage.
     - **Resource Collision**: No two operations overlap in time on the same machine.
     - **Sequence Precedence**: Sequence $N+1$ cannot start before Sequence $N$ finishes.
     - **Calendar Constraints**: Operations cannot begin during non-working daily maintenance/break windows (16:00 - 24:00 daily).
     - **Lateness**: Audits lateness against promised due dates.

4. **`handle_validation_result`**:
   - If valid: Transitions status to `VALIDATED` and routes to `human_approval`.
   - If invalid: Increments retry counter. If under limit, cycles dispatch heuristic and re-executes APS. If retries exceeded, halts with `VALIDATION_FAILED`.

5. **`human_approval`**:
   - Registers the schedule in SQLite (`approval_records` and `workflow_audit_logs`).
   - If no human decision is present in state, halts graph execution cleanly. State is persistently saved in SQLite.

6. **`handle_approval_decision`**:
   - Triggered when human planner submits `agent approve` or `agent reject`.
   - **Approval**: Sets status to `APPROVED`, records approval timestamp and planner notes.
   - **Rejection**: Archives the candidate into `candidate_history`, records rejection reason, increments revision count, adjusts dispatch rule or parameters based on planner guidance, and loops back to `run_aps`.
   - **Max Revisions**: If max revisions exceeded, terminates with `REJECTED_FINAL`.

7. **`finalize_decision`**:
   - Commits the final decision to `HistoricalCaseRecord` and audit trail.
   - Sets terminal status `COMPLETED_APPROVED` or `COMPLETED_REJECTED`.

---

## 3. Safety Boundaries & Guardrails

| Safety Rule | Implementation | Verification |
| :--- | :--- | :--- |
| **No Self-Approval** | Rejects any approval submission where approver is "agent", "system", "llm", "ai", etc. | `test_safety_boundary_agent_cannot_self_approve` |
| **Invalid Schedules Blocked** | `submit_approval` verifies `validation_report.is_valid == True`. Invalid schedules cannot be approved. | Checked in `submit_approval` and routing |
| **Mandatory Justification** | Rejections require a non-empty `reason` parameter explaining the planner's decision. | `test_safety_boundary_rejection_requires_reason` |
| **State Guarding** | Approvals can only be submitted for threads in `PENDING_APPROVAL` status. | `test_cannot_approve_already_finalized_investigation` |
| **Bounded Revisions** | Automated revision cycles are capped (default: 2 revisions) to prevent infinite loops. | `test_maximum_revision_limit_enforcement` |
| **Simulated Environment** | All scheduling and finalization logic is isolated to local datasets. No external manufacturing APIs are called. | Architectural constraint |

---

## 4. CLI Usage Guide

### 1. Generate a Candidate Production Schedule
```bash
# Run investigation, APS scheduling, independent validation, and pause for approval
python -m src.cli.main plan MAC-001-D1
```

### 2. View Pending Approvals Queue
```bash
python -m src.cli.main pending-approvals
```

### 3. Inspect Full Schedule Details and Validation Audit
```bash
python -m src.cli.main approval-details <investigation_id>
```

### 4. Approve a Candidate Schedule
```bash
python -m src.cli.main approve <investigation_id> --approver "Jane_Planner" --comment "Approved after reviewing changeovers"
```

### 5. Reject and Request Revision
```bash
python -m src.cli.main reject <investigation_id> --approver "Jane_Planner" --reason "High setup times. Switch to Minimize Setups dispatch rule."
```

### 6. Inspect Workflow State & History
```bash
python -m src.cli.main agent-status <investigation_id>
```
