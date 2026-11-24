# LangGraph Agent Workflow Architecture

This document describes the design, execution stages, tool selection mechanisms, and boundaries of the autonomous production scheduling agent implemented in Milestone 5.

---

## 1. High-Level Concept & Design Principles

The primary agent coordinates autonomous disruption investigation, multi-source evidence retrieval, and structured scheduling proposal generation using **LangGraph**.

### Core Boundaries & Principles
1. **Single-Agent Architecture**: A single orchestrator controls the entire investigation. No multi-agent sub-delegation is used.
2. **Read-Only Evidence Gathering**: The agent can only read factory ground truth, query the Knowledge Graph, and retrieve vector documents.
3. **Strict Non-Execution Boundary**: The agent prepares an **APSPlanProposal** proposal for rescheduling; it **never** directly alters production schedules, executes machine dispatch, or bypasses human approvals.
4. **Multi-Source Evidence Categorization**: Verifiable ground-truth data from operational tools (`[CONFIRMED FACT]`), topological multi-hop paths from the Knowledge Graph (`[knowledge_graph]`), and procedural guidelines from RAG (`[synthetic_demo]` or `[actual_document]`) are tracked separately with distinct provenance.
5. **Bounded Execution**: Hard, configurable limits (`max_iterations` and `max_tool_calls`) guarantee termination and prevent infinite loops.

---

## 2. LangGraph StateGraph Topology

```mermaid
flowchart TD
    START([START]) --> Init["initialize_investigation"]
    Init --> Select["select_tools (LLM Decision)"]
    Select --> Exec["execute_tools (Operational, KG, RAG)"]
    Exec --> Eval["evaluate_sufficiency"]

    Eval -- "Insufficient & within limits" --> Select
    Eval -- "Sufficient or Limit Reached" --> Assess["prepare_impact_assessment"]

    Assess --> Propose["prepare_aps_proposal"]
    
    Propose -- "auto_plan=False (Investigation Only)" --> END([END])
    Propose -- "auto_plan=True (End-to-End Planning)" --> RunAPS["run_aps (DummyAPSAdapter)"]
    
    RunAPS --> Val["validate_schedule (IndependentScheduleValidator)"]
    Val --> HVal{"handle_validation_result"}
    
    HVal -- "Valid" --> Checkpoint["human_approval (Persistent Checkpoint)"]
    HVal -- "Invalid & Retries Left" --> RunAPS
    HVal -- "Invalid & Retries Exceeded" --> Finalize["finalize_decision"]
    
    Checkpoint -- "Awaiting Planner Action" --> PAUSE([Halt & Save State])
    PAUSE -.->|Human Action: Approve/Reject| HDec{"handle_approval_decision"}
    
    HDec -- "Approved" --> Finalize
    HDec -- "Rejected & Revisions Left" --> RunAPS
    HDec -- "Rejected & Max Revisions Reached" --> Finalize
    
    Finalize --> END([END])
```

### Workflow Node Responsibilities
1. **`initialize_investigation`**: Sets up state variables, initializes tracking counters (`iteration = 1`, `tool_call_count = 0`), registers limits, and creates/resumes the thread ID.
2. **`select_tools`**: The LLM (Google Gemini Flash-Lite or deterministic Mock) inspects current evidence and history to select appropriate tools. Duplicate calls with identical parameters are automatically filtered.
3. **`execute_tools`**: Executes selected tools through `AgentToolRegistry`, extracts structured facts, and tags evidence with its exact provenance type.
4. **`evaluate_sufficiency`**: Verifies whether sufficient evidence was gathered or if `max_iterations` / `max_tool_calls` have been reached.
5. **`prepare_impact_assessment`**: Formulates a typed `ImpactAssessment` separating confirmed affected machines/orders from potential downstream risks and explicit uncertainties.
6. **`prepare_aps_proposal`**: Builds an `APSPlanProposal` adhering to the existing APS input schema (`rule`, `affected_order_ids`, `machine_overrides`).
7. **`run_aps`**: Converts proposal into `APSInput` and runs `DummyAPSAdapter.schedule()`, capturing KPIs and execution duration.
8. **`validate_schedule`**: Deterministically audits the schedule against machine eligibility, collisions, sequence precedence, and calendar limits via `IndependentScheduleValidator`.
9. **`handle_validation_result`**: Evaluates validation outcome; retries with alternative rules if invalid or proceeds to human checkpoint.
10. **`human_approval`**: Registers candidate schedule in SQLite approval table and persistently halts workflow awaiting human planner input.
11. **`handle_approval_decision`**: Resumes workflow upon human planner decision. Rejection triggers an archived revision cycle; approval proceeds to finalization.
12. **`finalize_decision`**: Updates terminal status (`COMPLETED_APPROVED` or `COMPLETED_REJECTED`) and records historical case logs.

---

## 3. Unified Tool Registry (`AgentToolRegistry`)

The agent selects tools dynamically across three distinct architectural layers:

| Layer | Tools | Provenance Classification |
| :--- | :--- | :--- |
| **Operational Tools** | `get_disruption_details`, `find_affected_orders`, `check_alternate_capacity`, `get_machine_status`, `get_material_inventory`, `get_routing_details`, `get_product_bom` | `[CONFIRMED FACT]` (Ground truth from factory CSVs) |
| **Knowledge Graph** | `kg_disruption_impact`, `kg_machine_impact`, `kg_material_dependencies` | `[knowledge_graph]` (Topological multi-hop structural paths) |
| **Local RAG** | `rag_retrieve_procedures`, `rag_retrieve_disruption_guidance`, `rag_retrieve_planning_policies` | `[synthetic_demo]` or `[actual_document]` (Procedural guidelines) |

---

## 4. SQLite Checkpointing & Thread Resumption

LangGraph checkpoints are persisted locally using `SqliteSaver` in `data/workflow_checkpoints.db`:
- Every state transition is recorded under a stable `investigation_id` (thread ID).
- Investigations can be inspected at any time via `sched-agent agent-status <thread_id>`.
- Halted or interrupted investigations can resume seamlessly via `sched-agent agent-resume <thread_id>`.

---

## 5. Offline & Testing Mode

To ensure automated CI and offline test reliability without requiring live Google Gemini credentials:
- `LLMClient` features a policy-driven deterministic mode (`mock_mode=True`).
- If `GEMINI_API_KEY` is absent, the system automatically falls back to deterministic mock reasoning without raising runtime errors.
