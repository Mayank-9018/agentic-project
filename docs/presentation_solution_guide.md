# Agentic AI System for Dynamic Production Scheduling — Presentation & Solution Documentation

This document provides the complete technical, architectural, operational, and business documentation for presenting the **Agentic AI Dynamic Production Scheduling** solution.

---

## 1. Where This Solution Lies in the SCOR Model

In the **SCOR (Supply Chain Operations Reference)** framework, this solution sits squarely in **Make (M)** — specifically **M1: Make-to-Stock** — and **Plan (P)** — specifically **P3: Plan Make** (short-term / operational production scheduling and exception management).

| SCOR Level | Process Code & Name | How This Solution Maps |
|---|---|---|
| **Level 1** | **Plan (P)** & **Make (M)** | Bridges operational production planning (`Plan`) with shop-floor execution (`Make`). |
| **Level 2** | **P3: Plan Make** & **M1: Make-to-Stock** | The synthetic factory (`IN-ELEC-01`) is explicitly modeled as a make-to-stock hybrid flow shop producing 3 industrial electrical products across 4 production stages (`cutting_preparation`, `fabrication_machining`, `assembly`, `testing_finishing`). |
| **Level 3** | **P3.4: Establish Production Plans** & **M1.1: Schedule Production Activities** | Responds dynamically to shop-floor exceptions (machine breakdowns, material shortages, demand surges) by re-evaluating capacity, material constraints, and routing eligibility, then proposing a validated finite-capacity schedule for human planner sign-off. |

**Key SCOR Value**: Traditional ERP/APS systems handle static **M1.1** scheduling well, but break down during **exception handling** between detection and re-scheduling. This Agentic AI layer automates the cross-system **investigate → impact-scope → re-plan → validate** loop while keeping the **APS engine** as the deterministic scheduler and the **Human Planner** as the final authority.

---

## 2. Problem Description & Time Taken (Decision Flow, Actors, Systems, Bottlenecks)

### Problem Description
In a make-to-stock hybrid flow shop (`6` machines, `4` stages, `25` planned orders over a `5`-day / `80`-working-hour horizon), unexpected disruptions—such as a machine breakdown (`MAC-*`), raw material shortage (`MAT-*`), or sudden demand surge (`SUR-*`)—render the baseline schedule infeasible or suboptimal.

### Actors & Systems Involved
- **Actors**: Shop-Floor Operator / Supervisor (reports disruption), Production Planner (investigates, re-runs APS, validates, approves/commits), Inventory/Maintenance Leads (consulted for alternate machines & stock).
- **Systems**: Disruption/MES Logs, ERP/Master Data (BOM, Routings, Orders, Inventory), APS Scheduling Engine (`aps_demo.py`), SOP/Maintenance Manuals, and Audit/Approval Records.

### Decision Flow & Simulated Time Taken (Manual vs. Agentic)
In `synthetic_factory/human_planner_simulator.py`, the manual planner workflow is modeled across 8 explicit stages (configurable simulation assumptions; not empirical plant timings):

| Stage | Manual Planner Activity | Simulated Manual Duration | Bottleneck / Pain Point |
|---|---|---|---|
| 1. `detect_disruption` | Notice alert / shop-floor report | **120 s** (2.0 min) | Unstructured plain-language reports require manual interpretation |
| 2. `collect_data` | Pull CSVs/ERP tables (orders, machines, inventory) | **360 s** (6.0 min) | Siloed tables; manual cross-referencing across 8+ files |
| 3. `identify_affected_products_orders` | Trace BOM + routing + active orders | **240 s** (4.0 min) | Multi-hop dependencies (Material → Product → Order; Machine → Stage → Order) are error-prone |
| 4. `assess_risk` | Check severity, due dates, priority orders | **180 s** (3.0 min) | Hard to weigh competing dispatch rules under time pressure |
| 5. `check_capacity_materials` | Verify alternate machines & safety stock | **240 s** (4.0 min) | Manual lookup of backup machine eligibility & stock reservations |
| 6. `prepare_scheduling_input` | Format disruption constraints for APS | **180 s** (3.0 min) | Manual parameter entry; risk of missed constraints |
| 7. `scheduler` | Run APS heuristic | **15 s** (0.25 min) | APS compute is fast; preparation & validation are the real bottlenecks |
| 8. `review_validate` | Check collisions, shift windows, precedence | **120 s** (2.0 min) | Manual spot-checking can miss calendar/eligibility violations |
| **Total** | **End-to-End Manual Re-planning** | **1,455 s (~24.25 min)** | **99% of time is spent on manual data gathering, dependency tracing, and validation**, not running the APS. |

With the **Agentic AI system**, stages 1–8 are executed programmatically via deterministic tools, Knowledge Graph traversal, RAG lookup, APS execution, and automated validation in **seconds**, leaving the human planner only the high-leverage **Review & Approve/Reject** decision.

---

## 3. Prompt Engineering: CoT vs. ReAct

This solution uses a **hybrid ReAct (Reason + Act) + Schema-Constrained Chain-of-Thought (CoT)** pattern implemented in `src/agent/llm.py`:

1. **Intake Parsing (`_live_parse_disruption_input`) — Zero-Assumptions CoT + Structured Extraction**:
   - The prompt injects Factory Master Data (`machines`, `materials`, `products`, sample `disruption_ids`) and explicit rules.
   - It requires a `reasoning` field (CoT) and enforces **zero assumptions**: if required fields (`machine_id`/`material_id`, `duration_days`) are missing, the LLM must set `needs_clarification: true` and generate a targeted `clarification_question` rather than guessing.
2. **Investigation Loop (`_live_plan_next_step`) — ReAct (Thought → Tool Calls → Observation → Next Step)**:
   - Each iteration outputs a `ToolCallDecision` JSON matching:
     - `thought` (explicit reasoning trace — **CoT**),
     - `tool_calls` (`[{"tool_name": "...", "arguments": {...}}]` — **Act**),
     - `is_investigation_complete` (boolean stopping criterion),
     - `recommended_rule` (constrained to `Forward ASAP`, `Minimize Setups`, or `Backward from Due Date`),
     - `uncertainties` (explicitly surfaced gaps).
   - Observations from executed tools are appended to `evidence` and `tool_history`, feeding the next ReAct cycle.

**Why ReAct + Structured JSON instead of pure CoT?**
- Pure CoT cannot verify live factory inventory, machine eligibility, or multi-hop order impacts without hallucinating.
- ReAct grounds every reasoning step in **tool outputs**, while Pydantic validators (`ToolCallDecision`, `DisruptionIntakeResult`) guarantee schema safety.

---

## 4. Architecture (Agents, Tools, Human-AI Hand-Offs, Autonomy Boundary)

### System Layers
1. **Intake & Interface Layer**: Typer + Rich CLI (`src/cli/main.py`) and optional Web UI / Colab Terminal (`agentic_production_scheduling_colab.ipynb`).
2. **Orchestration Layer (`src/agent/graph.py`)**: `ProductionSchedulingAgent` compiled as a stateful `LangGraph` `StateGraph` with `SQLite` checkpointing.
3. **Tooling & Knowledge Layer**:
   - **Operational Tools** (`src/tools/`): Ground-truth CSV repository queries (`src/data/repository.py`).
   - **Knowledge Graph** (`src/kg/`): `NetworkX` topological impact queries.
   - **RAG** (`src/rag/`): `ChromaDB` SOP & disruption playbook retrieval.
4. **Scheduling & Validation Layer**:
   - **APS Engine** (`src/aps/adapter.py` wrapping `synthetic_factory/aps_demo.py`).
   - **Independent Schedule Validator** (`src/validation/validator.py`).
5. **Human Approval & Persistence Layer** (`src/human/approval.py`, `src/storage/checkpoints.py`).

### Human-AI Hand-Offs & Autonomy Boundary
- **Inside AI Autonomy Boundary** (Autonomous):
  - Parsing plain-language disruptions (and asking for clarification when ambiguous).
  - Running read-only investigation tools, Knowledge Graph queries, and RAG lookups.
  - Selecting a dispatch rule (`Forward ASAP`, `Minimize Setups`, `Backward from Due Date`) and invoking the deterministic APS engine.
  - Running independent hard-constraint validation and auto-retrying if validation fails (up to `max_validation_retries=2`).
- **Outside AI Autonomy Boundary** (Strictly Human-Controlled):
  - **Committing a production schedule** (`APPROVED_COMMITTED`).
  - The workflow **always pauses** at `PENDING_APPROVAL` before `finalize_decision`.
  - **Safety Boundary**: Automated agents/LLMs cannot self-approve (`tests/test_milestone6.py::test_safety_boundary_agent_cannot_self_approve`). Rejection requires an explicit human `reason` and triggers bounded revision (`max_revisions=2`), after which excess rejections halt at `REJECTED_FINAL`.

---

## 5. Memory: Short-Term, Long-Term, and Feedback Loop

| Memory Type | Implementation | What Is Stored & How It Is Used |
|---|---|---|
| **Short-Term (Working) Memory** | `LangGraph` `AgentState` (`src/agent/state.py`) | Holds the active `disruption_id`, `iteration_count`, `tool_call_count`, `tool_history`, `evidence`, `kg_impact`, `rag_guidance`, `candidate_schedule`, `candidate_kpis`, `validation_report`, and `candidate_history` within a single investigation thread. |
| **Long-Term (Persistent) Memory** | `SQLite` (`data/workflow_checkpoints.db`) via `src/storage/checkpoints.py` + `ChromaDB` (`data/chroma_db`) | **`approval_records`**, **`workflow_audit_logs`**, **`historical_cases`** (storing past disruptions, actions, initial vs. revised KPIs, and human feedback), plus LangGraph checkpoints enabling process-restart resumption and ChromaDB SOP embeddings. |
| **Feedback Loop** | Human `reject_plan(reason)` → `handle_approval_decision` → `prepare_aps_proposal` | When a human planner rejects a schedule with feedback (e.g., *"Minimize late orders further"*), the feedback is recorded in `human_feedback` / `candidate_history`, the agent switches/re-evaluates the APS dispatch rule, re-runs `run_aps` + `validate_schedule`, and presents a revised candidate for approval. |

---

## 6. Single Agent vs. Multi-Agent — Why, and Tools Used

### Why Single-Agent (with Specialized Tooling) Instead of Multi-Agent?
We intentionally chose a **Single-Agent LangGraph State Machine** (`ProductionSchedulingAgent`) rather than a multi-agent swarm for four engineering reasons:
1. **Deterministic State & Auditability**: Manufacturing scheduling requires a single, traceable chain of custody from disruption → evidence → APS input → validation → human sign-off. A single `AgentState` avoids inter-agent message drift and race conditions.
2. **Low Latency & Cost**: ReAct tool calls within one bounded loop (`DEFAULT_MAX_ITERATIONS = 4`, `DEFAULT_MAX_TOOL_CALLS = 10`) avoid multi-agent handoff overhead.
3. **Clear Separation of Concerns via Deterministic Engines**: Instead of creating a "Validator Agent" or "Scheduler Agent" powered by an LLM, scheduling (`DummyAPSAdapter`) and validation (`IndependentScheduleValidator`) are **deterministic Python nodes** inside the graph—eliminating LLM hallucination in math and constraint checking.
4. **Easier Governance**: One thread ID (`investigation_id`) maps 1:1 to an audit log and approval record.

### Complete Tool Catalog (`src/agent/tools.py` — `AgentToolRegistry`)
- **Operational Factory Tools (9 tools)**:
  - `get_disruption_details(disruption_id)`
  - `find_affected_orders(disruption_id)`
  - `get_machine_status(machine_id, disruption_id=None)`
  - `get_machine_details(machine_id)`
  - `check_alternate_capacity(machine_id)`
  - `get_material_inventory(material_id)`
  - `get_product_bom(product_id)`
  - `get_routing_details(product_id)`
  - `get_production_order(order_id)`
- **Knowledge Graph Topological Tools (3 tools)**:
  - `kg_disruption_impact(disruption_id)`
  - `kg_machine_impact(machine_id)`
  - `kg_material_dependencies(material_id)`
- **RAG Semantic Retrieval Tools (3 tools)**:
  - `rag_retrieve_procedures(machine_id, query=None)`
  - `rag_retrieve_disruption_guidance(disruption_type, query=None)`
  - `rag_search_planning_docs(query, top_k=3)`

---

## 7. Safety Checks in Place (Guardrails)

1. **Zero-Assumptions Intake Guardrail**: `parse_disruption_input` refuses to guess missing machine IDs, material IDs, or durations; it halts and requests clarification (`needs_clarification=True`).
2. **Bounded Execution Guardrails**:
   - `DEFAULT_MAX_ITERATIONS = 4`
   - `DEFAULT_MAX_TOOL_CALLS = 10`
   - `max_validation_retries = 2`
   - `max_revisions = 2` (exceeding halts at `REJECTED_FINAL`).
3. **Structured Output Validation**: Pydantic `ToolCallDecision` and `DisruptionIntakeResult` validate and coerce LLM JSON outputs; `recommended_rule` is strictly constrained to `("Forward ASAP", "Minimize Setups", "Backward from Due Date")`.
4. **Independent Hard-Constraint Validator (`src/validation/validator.py`)**:
   - **Machine Eligibility**: Assigned machine must be in `op.eligible_machines`.
   - **Duration Sanity**: `end_hour > start_hour`.
   - **Shift / Calendar Compliance**: Operations cannot start during the daily 8-hour non-working window (`16:00–24:00` out of `24.0` hrs/day; `16.0` working hrs/day).
   - **Machine Collision Check**: No overlapping `[start_hour, end_hour]` intervals on the same machine.
   - **Sequence Precedence**: Downstream routing steps for an order cannot start before prior steps finish.
   - **Lateness & Delay Warnings**: Flags operations finishing past `due_hour`.
5. **Human-in-the-Loop Gate**: No schedule can reach `APPROVED_COMMITTED` without explicit human `approve_plan()` call; `reject_plan()` enforces non-empty justification (`reason`).
6. **Offline Deterministic Fallback**: If `GEMINI_API_KEY` is absent or unavailable, `LLMClient` falls back to deterministic policy execution (`_mock_plan_next_step`) for reproducible testing without external API failures.

---

## 8. LangGraph Workflow

The compiled `StateGraph` in `src/agent/graph.py` executes 12 nodes across 3 phases:

```text
START
  └─► initialize_investigation
        └─► select_tools ──► execute_tools ──► evaluate_sufficiency
                 ▲                                    │
                 └────── (need more evidence) ────────┤
                                                      ▼ (sufficient / limit reached)
                                        prepare_impact_assessment
                                                      │
                                                      ▼
                                         prepare_aps_proposal ◄─── (validation retry / human revision)
                                                      │
                                                      ▼
                                                   run_aps
                                                      │
                                                      ▼
                                            validate_schedule
                                                      │
                                                      ▼
                                         handle_validation_result
                                                      │ (valid)
                                                      ▼
                                             human_approval  [PAUSE: PENDING_APPROVAL]
                                                      │
                                                      ▼ (human resume)
                                         handle_approval_decision
                                            │               │
                                (approved)  ▼               ▼ (max revisions exceeded)
                                      finalize_decision ◄───┘
                                            │
                                            ▼
                                           END
```

---

## 9. Knowledge Graphs

- **Engine**: `NetworkX` (`DiGraph`) built in `src/kg/builder.py` and queried via `src/kg/interface.py`, persisted to `data/knowledge_graph.json`.
- **Purpose**: Captures relational dependencies across the factory that flat CSV tables obscure, enabling **multi-hop topological impact tracing**:
  - `Disruption` → `Machine` / `Material`
  - `Machine` → `Routing Step` → `Product` → `Production Order`
  - `Material` → `BOM` → `Product` → `Production Order`
- **Value**: When a disruption occurs (e.g., `MAC-001-D1` or a material shortage), `kg_disruption_impact` returns exact propagation paths and impacted order lists with human-readable explanations, which are also rendered visually in the Web UI and printed in the Colab terminal.

---

## 10. RAG (Retrieval-Augmented Generation)

- **Engine**: Local `ChromaDB` persistent vector store (`data/chroma_db`, collection `factory_knowledge_base`) managed via `src/rag/store.py` and `src/rag/tools.py`.
- **Indexed Knowledge**: Machine operating/maintenance procedures, disruption response playbooks (`machine_breakdown`, `material_shortage`, `demand_surge`), and planning guidelines.
- **Value**: Grounds the agent's operational recommendations and narrative explanations in plant-specific SOPs rather than generic LLM pretraining knowledge.

---

## 11. Prototype Results (Pilot vs. Manual, Frontier, Risks & Trade-offs)

### Prototype Results (Simulated Pilot vs. Manual Baseline)
- **Manual Baseline (`human_planner_simulator.py`)**: ~**1,455 seconds (~24.25 minutes)** simulated per disruption across 8 manual stages (`detect_disruption` through `review_validate`), where >98% of the time is manual data gathering, impact tracing, and constraint checking.
- **Agentic Prototype**:
  - Automates investigation, multi-hop KG impact scoping, RAG SOP lookup, APS execution, and 5-category hard-constraint validation in seconds.
  - Verified across **120** synthetic disruption experiment cases (`COM-*`, `MAC-*`, `MAT-*`, `SUR-*`) and automated unit/integration test suites covering CLI, KG, RAG, APS adapter, independent validator, LangGraph checkpoints, and HITL approval boundaries.

### The Frontier (Where AI Excels vs. Where Deterministic Systems Lead)
- **AI Frontier**: Translating unstructured shop-floor language into structured disruption events without guessing; selecting relevant diagnostic tools dynamically; synthesizing multi-source evidence into clear human-readable narratives ("What Changed & Why").
- **Deterministic Core**: Finite-capacity scheduling math (`DummyAPSAdapter`) and hard constraint verification (`IndependentScheduleValidator`) remain 100% deterministic—never delegated to LLM arithmetic.

### Risks & Trade-Offs
| Risk / Trade-Off | Impact | Mitigation in Prototype |
|---|---|---|
| **LLM Hallucination / Bad Tool Args** | Invalid rule or fabricated order ID | Schema validation (`Pydantic`), read-only ground-truth tools, `IndependentScheduleValidator` gate |
| **API Latency / Quota / Offline Outage** | Disruption response stalls | Configurable lightweight default (`flash-lite`), bounded iterations (`max=4`), offline deterministic fallback |
| **Over-Automation / Unsafe Commit** | Infeasible or costly schedule pushed to floor | Mandatory `PENDING_APPROVAL` human gate; agent cannot self-approve |
| **Local Prototype Storage** | `SQLite` + local `ChromaDB` single-node limit | Clean storage/interface abstractions (`src/storage/`, `src/rag/`) ready for Postgres/pgvector |

---

## 12. Governance (Audit Trail, Escalation Protocol, Monitoring Metrics)

1. **Audit Trail (`src/storage/checkpoints.py`)**:
   - `workflow_audit_logs`: Records every stage transition (`case_id`, `stage`, `status`, `details_json`, `timestamp`), including prompts sent to the LLM (`prompt_sent`), tool calls, and validation outcomes.
   - `approval_records`: Immutable decision log capturing `investigation_id`, `schedule_id`, `status`, `kpis_json`, `validation_summary_json`, `candidate_history_json`, `approver`, `comments`, and rejection `reason`.
   - `historical_cases`: Stores finalized runs with initial vs. revised KPIs and human feedback.
2. **Escalation Protocol**:
   - **Ambiguous Input**: Escalates immediately to the user via `needs_clarification=True`.
   - **Validation Failure**: Auto-retries up to `max_validation_retries=2`; if still invalid, halts and escalates to planner.
   - **Repeated Human Rejection**: Bounded to `max_revisions=2`; further rejection transitions to `REJECTED_FINAL` for manual planner override/escalation.
3. **Monitoring Metrics (`src/observability/tracer.py` + KPI tracking)**:
   - Optional **Langtrace** SDK integration (`ObservabilityManager`) for LLM latency, token usage, and trace spans.
   - Operational KPIs: `makespan_hours`, `late_orders`, `total_tardiness_hours`, `validation_passed`, `iteration_count`, `tool_call_count`, and `revision_count`.

---

## 13. Business Case

- **Problem Cost**: Unplanned machine breakdowns and material shortages cause cascading late deliveries, rush setups, and ~24+ minutes of planner firefighting per event (multiplied across shifts and plants).
- **Quantifiable Value Drivers**:
  1. **Planner Time Compression**: Reduces data collection, impact tracing, and schedule validation overhead from ~24 min/event to <1 min of human review & sign-off.
  2. **Schedule Quality & On-Time Delivery**: Evaluates alternate dispatch rules (`Minimize Setups`, `Backward from Due Date`, `Forward ASAP`) and backup machine capacity systematically to minimize `late_orders` and `total_tardiness_hours`.
  3. **Zero-Defect Compliance**: Automated `IndependentScheduleValidator` eliminates human oversight errors (double-booked machines, shift-break violations, ineligible machine assignments).
  4. **Institutional Memory**: Captures every disruption, rationale, and planner feedback in `SQLite` + `ChromaDB` for continuous operational learning.

---

## 14. Rollout Plan

| Phase | Scope | Key Activities & Exit Criteria |
|---|---|---|
| **Phase 1: Shadow Mode (Weeks 1–3)** | Single pilot line / synthetic twin (`IN-ELEC-01` equivalent) | Run agent alongside human planners in read-only shadow mode; compare agent-proposed schedules vs. manual planner decisions; validate KPI parity and zero constraint violations. |
| **Phase 2: Human-in-the-Loop Pilot (Weeks 4–8)** | 1 production plant, daytime shifts | Planners use the CLI/UI for live disruption intake, KG impact review, and APS re-scheduling with mandatory `PENDING_APPROVAL` sign-off; track time-to-decision and planner acceptance rate. |
| **Phase 3: Enterprise Integration (Weeks 9–14)** | Live ERP/MES + production APS | Replace CSV repository with live ERP/MES connectors, migrate `SQLite`/`ChromaDB` to managed PostgreSQL + vector store, enable Langtrace observability, and enforce RBAC on `approve`/`reject`. |
| **Phase 4: Multi-Plant Scale & Continuous Learning (Weeks 15+)** | Multiple plants | Feed `historical_cases` and planner rejection reasons back into RAG playbooks and rule-selection heuristics; expand SCOR coverage into **S2 (Source)** supplier lead-time disruptions. |
