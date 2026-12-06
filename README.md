# Agentic AI Dynamic Production Scheduling

An **Agentic AI** assistant for make-to-stock manufacturing that responds to shop-floor disruptions (machine breakdowns, material shortages, demand surges) by investigating root causes, tracing downstream impact, generating a finite-capacity schedule, validating hard constraints, and pausing for **human planner approval**.

> **Powered by Live Google Gemini** — requires `GEMINI_API_KEY` in `.env` for natural-language disruption intake and agentic investigation.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
```
Add your Gemini API key to `.env`:
```ini
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL_ID=gemini-3.5-flash-lite
```

### 3. Choose How You Want to Run It

| Mode | Command / File | Best For |
|---|---|---|
| **Web UI** | `python cli.py ui` | Interactive dashboard, plain-language disruption intake, Knowledge Graph visualization, & one-click approval |
| **Terminal CLI** | `python cli.py plan MAC-001-D1` | Scriptable terminal workflows, CI, & step-by-step inspection |
| **Google Colab** | [`agentic_production_scheduling_colab.ipynb`](agentic_production_scheduling_colab.ipynb) | Terminal-only (no GUI) cloud notebook submission & interactive walkthrough |

---

## How It Works

```text
Shop-Floor Disruption (Plain Language or ID)
   │
   ▼
LangGraph Agent (src/agent/graph.py)
   ├── Operational Tools  ──► Factory CSVs (orders, inventory, routings, machines)
   ├── Knowledge Graph    ──► NetworkX multi-hop impact tracing
   └── Local RAG          ──► ChromaDB SOPs & disruption playbooks
   │
   ▼
Deterministic APS Engine (synthetic_factory/aps_demo.py)
   └── Generates candidate schedule (Forward ASAP / Minimize Setups / Backward from Due Date)
   │
   ▼
Independent Constraint Validator (src/validation/validator.py)
   └── Verifies machine eligibility, shifts, collisions, and routing precedence
   │
   ▼
Human-in-the-Loop Gate (PENDING_APPROVAL)
   ├── Approve ──► Committed (APPROVED_COMMITTED)
   └── Reject with reason ──► Agent revises schedule (bounded)
```

- **APS stays deterministic**: The AI agent never invents schedule math; it prepares inputs and selects dispatch rules for the finite-capacity APS engine.
- **Human stays in control**: The agent cannot self-approve a schedule. Every candidate pauses in SQLite (`data/workflow_checkpoints.db`) until a human planner approves or rejects it.

---

## Using the Web UI

Start the local FastAPI + EasyUI web application:
```bash
python cli.py ui
```
Then open `http://127.0.0.1:8000` in your browser to:
- Select your Gemini model (`Gemini 3.5 Flash Lite`, `3.8 Flash`, `4 Argon`, `4 Hydrogen`).
- Describe a disruption in plain language (e.g., *"Machine M-FAB-01 broke down for 2 days"*).
- Inspect the **Knowledge Graph**, **Agent Activity** timeline, **KPI impact**, and **What Changed & Why** schedule diff.
- **Approve** or **Reject with feedback** directly from the dashboard.

---

## Using the Terminal CLI

### Everyday Planning Workflow
```bash
# 1. Check system configuration & factory overview
python cli.py status

# 2. Investigate a disruption, build & validate a candidate schedule, and pause for approval
python cli.py plan MAC-001-D1

# 3. View schedules waiting for human sign-off
python cli.py pending-approvals

# 4. Inspect KPIs and constraint validation report
python cli.py approval-details <investigation_id>

# 5a. Approve and commit the schedule
python cli.py approve <investigation_id> --approver "Jane_Planner" --comment "Approved"

# 5b. Or reject with feedback to trigger an agent revision
python cli.py reject <investigation_id> --approver "Jane_Planner" --reason "Minimize setups"
```

<details>
<summary><strong>More CLI Commands (Factory Inspection, Knowledge Graph, RAG, Baseline APS)</strong></summary>

#### Factory & Disruption Inspection
```bash
python cli.py inspect-case COM-001                       # Inspect an experiment case & impacted orders
python cli.py disruption-details MAC-001-D1              # View disruption type, severity & duration
python cli.py affected-orders MAC-001-D1                 # List orders affected by a disruption
python cli.py inventory MAT-001                          # Check available, reserved & safety stock
python cli.py routing PRD-001                            # View 4-stage routing & eligible machines
python cli.py machine-details M-FAB-01 --disruption-id MAC-001-D1
```

#### Knowledge Graph (NetworkX)
```bash
python cli.py kg-build --format json                     # Build & save graph to data/knowledge_graph.json
python cli.py kg-status                                  # Show node & edge counts
python cli.py kg-disruption MAC-001-D1                   # Multi-hop disruption propagation paths
python cli.py kg-machine M-FAB-01                        # Downstream products & orders for a machine
python cli.py kg-material MAT-001                        # BOM & supplier dependencies for a material
python cli.py kg-product PRD-001                         # Product BOM & routing footprint
python cli.py kg-order ORD-001                           # Order material & routing footprint
```

#### Local RAG (ChromaDB)
```bash
python cli.py rag-ingest                                 # Ingest SOPs & disruption playbooks
python cli.py rag-status                                 # Check ChromaDB collection status
python cli.py rag-disruption machine_breakdown           # Retrieve disruption guidance
python cli.py rag-machine M-FAB-01                       # Retrieve machine procedures
python cli.py rag-search "alternate machine setup"       # Semantic search over planning docs
```

#### Baseline APS, Validation & Manual Simulator
```bash
python cli.py run-baseline-aps --rule "Forward ASAP"     # Run APS without disruption agent
python cli.py validate-schedule --rule "Forward ASAP"    # Run independent hard-constraint audit
python cli.py simulate-human COM-001                     # Replay simulated manual planner timings
```

</details>

---

## Project Structure

```text
agentic-project/
├── cli.py                                       # CLI entrypoint
├── agentic_production_scheduling_colab.ipynb    # Google Colab terminal-only notebook
├── requirements.txt                             # Python dependencies
├── .env.example                                 # Environment template
├── docs/
│   ├── architecture.md                          # Detailed component interfaces
│   └── presentation_solution_guide.md           # Full presentation & business case doc
├── synthetic_factory/                           # Synthetic factory dataset, APS & human simulator
│   ├── dataset/                                 # CSV master data (machines, BOM, orders, disruptions)
│   ├── aps_demo.py                              # Finite-capacity APS heuristic engine
│   └── human_planner_simulator.py               # Simulated manual planner timing baseline
├── src/
│   ├── config.py                                # Pydantic Settings (.env)
│   ├── data/                                    # CSV repository & domain models
│   ├── tools/                                   # Deterministic factory lookup tools
│   ├── kg/                                      # NetworkX Knowledge Graph builder & queries
│   ├── rag/                                     # ChromaDB local RAG store & retrieval
│   ├── aps/                                     # APS adapter & KPI calculator
│   ├── validation/                              # Independent hard-constraint schedule validator
│   ├── agent/                                   # LangGraph workflow, tools & Gemini/Mock LLM client
│   ├── human/                                   # Human-in-the-loop approval protocol
│   ├── storage/                                 # SQLite checkpoints, audit logs & approval records
│   ├── observability/                           # Optional Langtrace setup
│   ├── cli/                                     # Typer + Rich CLI
│   └── web/                                     # FastAPI + EasyUI web interface
└── tests/                                       # Unit & integration test suite
```

---

## Running Tests

Run the project test suite:
```bash
python -m unittest discover tests -v
```

Run the synthetic factory tests:
```bash
python -m unittest discover synthetic_factory -v
```
