"""Synthetic staged human-planner workflow for the tabular factory dataset.

All durations are configurable simulation assumptions, never empirical timings.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from aps_demo import build_schedule, load_data as load_aps_data

DEFAULT_DURATIONS_SECONDS = {
    "detect_disruption": 120, "collect_data": 360,
    "identify_affected_products_orders": 240, "assess_risk": 180,
    "check_capacity_materials": 240, "prepare_scheduling_input": 180,
    "scheduler": 15, "review_validate": 120,
}
ASSUMPTION_LABEL = "SIMULATED HUMAN PLANNER TIMINGS — configurable assumptions; not empirical data"


class SchedulerAdapter(Protocol):
    """Define the small interface expected from a scheduler integration."""
    def schedule(self, case: dict[str, Any], scheduling_input: dict[str, Any]) -> Any:
        """Return a scheduler result for the case and prepared input."""
        ...


class MockTimingScheduler:
    """Represent scheduler-stage timing without generating a production schedule."""
    def schedule(self, case: dict[str, Any], scheduling_input: dict[str, Any]) -> dict[str, Any]:
        """Return an explicit timing-only result for the requested case."""
        return {"mode": "mock_timing_only", "schedule_generated": False,
                "note": "No scheduler implementation was available; timing placeholder only."}


class DemoAPSScheduler:
    """Adapter that runs the illustrative APS heuristic against the selected case."""
    def __init__(self, folder: Path):
        """Load the dataset once so repeated calls reuse the same tables."""
        self.data = load_aps_data(folder)

    def schedule(self, case: dict[str, Any], scheduling_input: dict[str, Any]) -> dict[str, Any]:
        """Generate a demo schedule for orders identified as affected by the case."""
        rows = build_schedule(self.data,
                              order_ids={o["order_id"] for o in scheduling_input["affected_orders"]})
        return {"mode": "dummy_aps_heuristic", "schedule_generated": True,
                "operation_count": len(rows), "schedule": rows}


def _read(folder: Path, filename: str) -> list[dict[str, str]]:
    """Read one CSV table from the supplied dataset directory."""
    with (folder / filename).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_case(folder: Path, case_id: str) -> dict[str, Any]:
    """Load a case's event rows together with the factory reference tables."""
    cases = _read(folder, "experiment_cases.csv")
    case_rows = [r for r in cases if r["experiment_case_id"] == case_id]
    if not case_rows:
        raise KeyError(f"Unknown experiment case: {case_id}")
    case = case_rows[0]
    events = _read(folder, "disruptions.csv")
    wanted = set(filter(None, case["disruption_ids"].split("|")))
    case_events = [e for e in events if e["disruption_id"] in wanted]
    return {"case": case, "events": case_events,
            "machines": _read(folder, "machines.csv"), "products": _read(folder, "products.csv"),
            "materials": _read(folder, "materials.csv"), "bom": _read(folder, "bom.csv"),
            "inventory": _read(folder, "inventory.csv"), "orders": _read(folder, "production_orders.csv"),
            "routing": _read(folder, "routing.csv")}


def run_case(data: dict[str, Any], durations: dict[str, float] | None = None,
             scheduler: SchedulerAdapter | None = None,
             start_timestamp: str = "2026-01-01T00:00:00+00:00") -> dict[str, Any]:
    """Simulate the planner workflow and return timestamped stage records.

    Stage durations are configurable simulation assumptions. A scheduler adapter
    supplies schedule output; elapsed time is the sum of completed stage durations.
    """
    times = dict(DEFAULT_DURATIONS_SECONDS)
    if durations:
        unknown = set(durations) - set(times)
        if unknown:
            raise ValueError(f"Unknown duration stages: {sorted(unknown)}")
        times.update(durations)
    if any(float(v) < 0 for v in times.values()):
        raise ValueError("Stage durations must be non-negative")
    case, events = data["case"], data["events"]
    stages = ["detect_disruption", "collect_data", "identify_affected_products_orders",
              "assess_risk", "check_capacity_materials", "prepare_scheduling_input", "scheduler", "review_validate"]
    event_materials = {e["affected_material_id"] for e in events if e["affected_material_id"]}
    event_machines = {e["affected_machine_id"] for e in events if e["affected_machine_id"]}
    bom_product_materials: dict[str, set[str]] = {}
    for line in data["bom"]:
        bom_product_materials.setdefault(line["product_id"], set()).add(line["material_id"])
    affected = []
    # An order is affected when it uses an event material or any machine on its route.
    for order in data["orders"]:
        route = [r for r in data["routing"] if r["product_id"] == order["product_id"]]
        route_machines = set("|".join(r["eligible_machine_ids"] for r in route).split("|"))
        if (event_materials & bom_product_materials.get(order["product_id"], set()) or event_machines & route_machines):
            affected.append(order)
    activity_log, elapsed = [], 0.0
    t0 = datetime.fromisoformat(start_timestamp)
    result = None
    # Record every stage, including skipped and failed work, for an auditable timeline.
    for stage in stages:
        outcome, detail = "completed", {}
        try:
            if stage == "detect_disruption":
                detail = {"event_count": len(events), "event_ids": [e["disruption_id"] for e in events]}
                if not events:
                    outcome, detail = "skipped", {"reason": "case has no disruption events"}
            elif stage == "collect_data":
                detail = {"record_counts": {k: len(data[k]) for k in ("machines", "products", "materials", "bom", "inventory", "orders", "routing", "events")}}
            elif stage == "identify_affected_products_orders":
                detail = {"affected_order_ids": [o["order_id"] for o in affected],
                          "affected_product_ids": sorted({o["product_id"] for o in affected})}
            elif stage == "assess_risk":
                detail = {"severity": sorted({e["severity"] for e in events}),
                          "scenarios": sorted({e["disruption_type"] for e in events}),
                          "affected_order_count": len(affected)}
            elif stage == "check_capacity_materials":
                inv = {r["material_id"]: float(r["available_quantity"]) - float(r["reserved_quantity"]) for r in data["inventory"]}
                detail = {"affected_machine_ids": sorted(event_machines), "affected_material_ids": sorted(event_materials),
                          "available_affected_materials": {m: inv.get(m, 0) for m in sorted(event_materials)}}
            elif stage == "prepare_scheduling_input":
                detail = {"order_ids": [o["order_id"] for o in affected], "case_id": case["experiment_case_id"], "prepared": True}
            elif stage == "scheduler":
                if scheduler is None:
                    outcome, detail = "skipped", {"reason": "no scheduler adapter configured"}
                else:
                    result = scheduler.schedule(case, {"affected_orders": affected, "case_id": case["experiment_case_id"]})
                    detail = {"scheduler_result": result}
            elif stage == "review_validate":
                if result is None:
                    outcome, detail = "skipped", {"reason": "no scheduler result to review"}
                else:
                    detail = {"reviewed": True, "scheduler_result_present": True}
        except Exception as exc:  # retain failures in the auditable stage log
            outcome, detail = "failed", {"error_type": type(exc).__name__, "error": str(exc)}
        duration = float(times[stage]) if outcome == "completed" else 0.0
        start = t0 + timedelta(seconds=elapsed)
        elapsed += duration
        activity_log.append({"stage": stage, "status": outcome, "start_timestamp": start.isoformat(),
                             "end_timestamp": (t0 + timedelta(seconds=elapsed)).isoformat(),
                             "duration_seconds": duration, "assumed_stage_duration_seconds": float(times[stage]),
                             "detail": detail})
    return {"assumption_label": ASSUMPTION_LABEL, "case_id": case["experiment_case_id"],
            "case_inputs": {"scenario": case["scenario"], "random_seed": case["random_seed"],
                            "disruption_ids": case["disruption_ids"]},
            "stage_durations_seconds": times, "started_at": t0.isoformat(),
            "finished_at": (t0 + timedelta(seconds=elapsed)).isoformat(),
            "experiment_elapsed_seconds": elapsed, "activity_log": activity_log}


def main() -> None:
    """Parse workflow inputs, run one case, and print or save its JSON timing record."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("dataset"))
    p.add_argument("--case", required=True, help="experiment_case_id, e.g. MAC-001")
    p.add_argument("--durations", type=Path, help="JSON object overriding stage durations in seconds")
    p.add_argument("--out", type=Path, help="write JSON result; default prints to stdout")
    p.add_argument("--use-mock-scheduler", action="store_true", help="workflow timing only; does not create a schedule")
    p.add_argument("--run-aps", action="store_true", help="run the illustrative dataset-backed APS heuristic")
    args = p.parse_args()
    durations = json.loads(args.durations.read_text(encoding="utf-8")) if args.durations else None
    result = run_case(load_case(args.dataset, args.case), durations,
                      DemoAPSScheduler(args.dataset) if args.run_aps else
                      MockTimingScheduler() if args.use_mock_scheduler else None)
    encoded = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
