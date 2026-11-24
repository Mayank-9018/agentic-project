# Agentic AI System for Dynamic Production Scheduling

An Agentic AI system that coordinates disruption investigation, factory information retrieval, impact and risk reasoning, APS (Advanced Planning and Scheduling) interaction, schedule validation, and human approval in a make-to-stock manufacturing environment.

---

## Key Principles & Design

- **APS as the Engine**: The APS remains the deterministic finite-capacity scheduling heuristic engine. The AI agent coordinates disruption detection, root-cause investigation, impact scoping, constraint validation, and explanation.
- **Human-in-the-Loop**: The system strictly enforces human planner approval before any revised schedule is committed to production.
- **Preserved Existing Assets**: The foundational synthetic factory datasets, human planner simulator, timing logger, and dummy APS in `synthetic_factory/` are preserved intact.
- **Local Prototype**: Initial storage for workflow checkpoints, cases, and embeddings are local (`SQLite` and `ChromaDB`), requiring no external database servers or cloud infrastructure.

---

## Project Structure

```text
agentic-project/
├── .env.example                     # Environment variable template (no credentials)
├── .gitignore                       # Git ignore rules
├── requirements.txt                 # Project Python dependencies
├── cli.py                           # CLI entrypoint script
├── docs/
│   └── architecture.md              # Detailed architecture & component interfaces
├── synthetic_factory/               # Existing working components (Intact)
│   ├── dataset/                     # CSV datasets (BOM, orders, machines, etc.)
│   ├── aps_demo.py                  # Illustrative APS heuristic & Tkinter app
│   ├── human_planner_simulator.py   # Human planning simulator & timing logger
│   └── generate_dataset.py          # Deterministic dataset generator
├── src/                             # Core system modules
│   ├── config.py                    # Pydantic Settings & environment config
│   ├── cli/                         # Typer CLI application
│   │   └── main.py
│   ├── data/                        # Factory CSV data access models & repository
│   │   ├── models.py
│   │   └── repository.py
│   ├── aps/                         # APS adapter wrapping aps_demo
│   │   ├── adapter.py
│   │   └── models.py
│   ├── validation/                  # Independent schedule validator
│   │   └── validator.py
│   ├── human/                       # Human approval protocol & console prompt
│   │   └── approval.py
│   ├── agent/                       # Agent state, tools, and LangGraph workflow
│   │   ├── state.py
│   │   ├── tools.py
│   │   └── graph.py
│   ├── kg/                          # NetworkX knowledge graph interface
│   │   └── interface.py
│   ├── rag/                         # ChromaDB local RAG retrieval interface
│   │   └── interface.py
│   ├── storage/                     # SQLite checkpointer & historical cases
│   │   └── checkpoints.py
│   └── observability/               # Langtrace observability setup
│       └── tracer.py
└── tests/                           # Unit and integration test suite
    ├── test_cli.py
    ├── test_config.py
    ├── test_data_access.py
    ├── test_aps_adapter.py
    ├── test_validator.py
    └── test_human_approval.py
```

---

## Installation & Setup

### Prerequisites
- Python 3.10+ (Python 3.11 recommended)
- Git

### 1. Clone & Install Dependencies

```powershell
# Clone the repository and navigate into the workspace
cd agentic-project

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Configuration

Copy `.env.example` to `.env`:

```powershell
cp .env.example .env
```

The system starts cleanly without requiring a `GEMINI_API_KEY`. Offline commands (status, inspect-case, APS scheduling, validation, human simulation) run without credentials.

When ready to enable the Gemini agent in later milestones, edit `.env`:
```ini
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL_ID=gemini-2.0-flash-lite
```

---

## Running the CLI

The system includes a Typer CLI entrypoint (`cli.py`).

### Check System Status & Factory Configuration
```powershell
python cli.py status
```
Displays system settings, Gemini API status, factory metadata, machine counts, catalog products, and disruption cases.

### Inspect a Disruption Experiment Case
```powershell
python cli.py inspect-case COM-001
```
Loads an experiment case, displays its disruption events (machine breakdown, material shortages, demand surges), and lists all impacted orders.

### Run the Baseline APS Scheduler
```powershell
python cli.py run-baseline-aps --rule "Forward ASAP"
```
Executes the dummy APS heuristic on all planned orders and outputs schedule KPIs (on-time orders, late orders, changeover hours, utilization, and bottlenecks). Supported rules:
- `Forward ASAP`
- `Backward from Due Date`
- `Minimize Setups`

### Validate a Schedule with the Independent Validator
```powershell
python cli.py validate-schedule --rule "Forward ASAP"
```
Generates a schedule through the APS adapter and performs an independent constraint audit checking:
- Machine overlaps / collisions
- Route sequence / precedence violations
- Resource eligibility
- Working-hours calendar compliance (16h shift, 8h off-shift break)
- Lateness flags

### Replay the Existing Human Planner Simulator
```powershell
python cli.py simulate-human COM-001
```
Executes the synthetic human planner simulator to record baseline timings across the 8 investigation and scheduling stages.

### Milestone 2: Operational Factory Tools Commands

#### Inspect Disruption Details
```powershell
python cli.py disruption-details MAC-001-D1
```
Displays disruption type, affected resource, occurrence days, duration, withheld quantities, and severity.

#### Identify Impacted Orders
```powershell
python cli.py affected-orders MAC-001-D1
```
Cross-references disruption events against product routings and BOMs to identify all affected production orders with explicit impact justifications.

#### Query Material Inventory
```powershell
python cli.py inventory MAT-001
```
Displays inventory levels clearly broken down by Available Stock, Allocated / Reserved Stock, Net Free Stock, and Safety Stock Threshold.

#### View Product Routing Sequence
```powershell
python cli.py routing PRD-001
```
Displays the 4 sequential manufacturing stages, eligible machine IDs, setup hours, and unit processing run-times.

#### Evaluate Machine Status & Alternate Capacity
```powershell
python cli.py machine-details M-FAB-01 --disruption-id MAC-001-D1
```
Inspects nominal machine capacity, operational availability under disruption, and evaluates alternate machines in the same stage (distinguishing eligibility, availability, and capacity limits).

---

### Milestone 3: Knowledge Graph (NetworkX) Commands

#### Build & Persist the Factory Knowledge Graph
```powershell
python cli.py kg-build --format json
```
Constructs the directed NetworkX Knowledge Graph (350 nodes, 463 edges) from factory master data and persists it to `data/knowledge_graph.json`. Supports `--format graphml` as well.

#### Check Knowledge Graph Status & Entity Counts
```powershell
python cli.py kg-status
```
Inspects graph scale, entity node counts (Machines, Products, Materials, Suppliers, Orders, Operations, Disruptions), and edge relationship distributions.

#### Machine Impact Analysis
```powershell
python cli.py kg-machine M-FAB-01
```
Traces all routing operations requiring `M-FAB-01`, catalog products using them, and all 25 affected production orders, along with eligible alternate machines (`M-FAB-02`).

#### Material Dependency Analysis
```powershell
python cli.py kg-material MAT-001
```
Traces BOM usages, component supplier (`SUP-001`), dependent products, and all demanding orders with total demanded material volume.

#### Product Architecture Footprint
```powershell
python cli.py kg-product PRD-001
```
Displays product Bill of Materials, sequential routing operations, eligible machines per stage, and planned orders.

#### Order Multi-Hop Footprint
```powershell
python cli.py kg-order ORD-001
```
Traces order quantity scaled BOM material requirements, sequential routing execution steps, and eligible machine alternatives.

#### Multi-Hop Disruption Impact Tracing
```powershell
python cli.py kg-disruption MAC-001-D1
```
Traces multi-hop propagation paths from disruption events to machines/materials, through operations and products, down to individual planned production orders with human-readable impact explanations.

---

### 5. Autonomous Planning, Schedule Validation, and Human Approval (Milestones 5 & 6)

#### Run Autonomous Disruption Investigation
```powershell
python cli.py agent-investigate MAC-001-D1
```
Runs the bounded LangGraph reasoning loop, autonomously querying operational tools, Knowledge Graph, and RAG to produce a structured `ImpactAssessment` and `APSPlanProposal`.

#### Run End-to-End Dynamic Planning
```powershell
python cli.py plan MAC-001-D1
```
Executes the full pipeline: investigates disruption, generates candidate schedule via `DummyAPSAdapter`, audits schedule via `IndependentScheduleValidator`, and pauses at persistent SQLite `human_approval` checkpoint.

#### View Pending Approvals Queue
```powershell
python cli.py pending-approvals
```
Lists all candidate schedules awaiting review by a human production planner.

#### Inspect Full Approval & Validation Details
```powershell
python cli.py approval-details <investigation_id>
```
Displays candidate schedule metrics, constraint audit report, and past revision history.

#### Approve Candidate Schedule
```powershell
python cli.py approve <investigation_id> --approver "Jane_Planner" --comment "Approved for simulated execution"
```
Finalizes simulated planning decision with `COMPLETED_APPROVED` status. Note: The AI agent cannot approve its own proposal.

#### Reject and Request Controlled Revision
```powershell
python cli.py reject <investigation_id> --approver "Jane_Planner" --reason "High setup times. Minimize setups."
```
Archives the rejected candidate, adjusts the dispatch rule, and generates a revised candidate schedule (version 2) paused for re-review.

---

## Running Tests

Run the comprehensive test suite (98 tests covering all milestones):
```powershell
python -m unittest discover tests -v
```

Run the existing synthetic factory tests:
```powershell
cd synthetic_factory
python -m unittest test_human_planner_simulator test_aps_demo -v
cd ..
```
