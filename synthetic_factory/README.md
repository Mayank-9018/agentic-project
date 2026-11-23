# Synthetic Factory Planning Demo

This workspace contains reproducible factory reference data, a human planner process simulator, stage and total time recording, and a native desktop APS demonstration. The dataset is synthetic; the CSV tables omit a per-row synthetic label column. Planner durations are configurable illustrative assumptions, not measured human performance.

## Dataset

Generate the factory tables and configuration with:

```powershell
python generate_dataset.py --seed 20261107 --out dataset --validate
```

The data includes machines, products, materials, BOM, inventory, orders, routings, disruption experiment cases, and factory configuration. The APS application reads machine, product, order, routing, BOM, material, and inventory tables; it does not load or plan around disruption data.

### Dataset coverage for the APS demo

The retained data is enough to derive a demonstrative schedule: order quantity, priority, release/due day, operation sequence, eligible machines, processing time per unit, and base setup time are present. BOM, inventory, product, and machine master data are also available. The UI derives operation rows from orders and routing rather than storing operations separately.

The data is not a complete industrial APS model. It has no product-family-to-product-family setup matrix, actual tooling/fixture constraints, detailed shift calendar or holidays, maintenance calendar, material receipts by date, labor constraints, or actual production/delivery results. Setup transitions and tooling notes in the GUI are illustrative assumptions; lateness, utilization, and bottlenecks are calculated from the demo schedule. The Gantt currently uses four representative machines; the source machine table contains six machines, including two alternate resources not shown in that four-row view.

## Human process and timing record

The process simulator records timestamps, status, assumed duration, and detail for disruption detection, data collection, impact identification, risk assessment, capacity/material checks, scheduling preparation, scheduling, and review. Run a case such as:

```powershell
python human_planner_simulator.py --dataset dataset --case COM-001 --run-aps --out run_logs/COM-001.json
```

`experiment_elapsed_seconds` is total simulated workflow duration. Each stage has `duration_seconds`; configure assumptions with a JSON file passed as `--durations`. The scheduler duration is an assumption, not a measurement of APS computation.

## Native APS application

Run the Tkinter desktop application with Python 3.10+:

```powershell
python aps_demo.py
```

The native window is organized into these sections:

- **Problems:** unscheduled work, late orders, and bottleneck resources.
- **Unscheduled Operations:** operation-level queue. Drag an operation onto an eligible Gantt resource and time; schedule its predecessor first.
- **Gantt:** finite resource timelines with hourly labels, grey non-working periods, setup wedges, late flags, and collision-aware drag movement.
- **Plots:** on-time/late order counts and resource utilization.
- **Resources & Utilization:** operation load and modeled utilization by resource.
- **Schedule Statistics:** totals for orders, operations, late work, changeovers, utilization, and bottlenecks.
- **Operation Properties Profile:** selected operation's part, batch, setup assumption, tooling note, and route neighbors.

KPI cards for delivery, changeover, on-time orders, late orders, utilization, and bottlenecks update as the plan changes. Manual drag-and-drop is supported; the optional auto-scheduler remains available for the three demo rules. Machine overlap and route precedence are checked. Setup and tooling values include illustrative assumptions. The APS uses only normal orders and master data; disruption scheduling is not part of this application. It is a demonstration heuristic, not a production optimizer.

The rules are `Forward ASAP`, `Backward from Due Date`, and `Minimize Setups`. `--smoke` builds an example schedule without opening the window:

```powershell
python aps_demo.py --smoke
python aps_demo.py --smoke --rule "Backward from Due Date"
```

## Timing-only workflow mode

To record process steps without generating a schedule, use `--use-mock-scheduler`. Omitting either scheduler flag leaves scheduling/review stages skipped. Stage durations remain illustrative assumptions.

## Smoke checks

```powershell
python generate_dataset.py --seed 20261107 --out dataset --validate
python aps_demo.py --smoke
python -m unittest test_human_planner_simulator test_aps_demo -v
```
