#!/usr/bin/env python3
"""Generate a reproducible, entirely synthetic Indian electrical factory dataset.

This module creates reference data only. It does not implement scheduling or agents.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

HORIZON_DAYS = 5
SHIFTS_PER_DAY = 2
SHIFT_HOURS = 8
HORIZON_HOURS = HORIZON_DAYS * SHIFTS_PER_DAY * SHIFT_HOURS
STAGES = ["cutting_preparation", "fabrication_machining", "assembly", "testing_finishing"]
FAMILIES = ["motor_control_panel", "distribution_board", "circuit_breaker_assembly"]
SCENARIOS = ["machine_breakdown", "material_shortage", "demand_surge", "combined"]

MACHINES = [
    ("M-CUT-01", "Cutting and preparation cell 1", STAGES[0], 16),
    ("M-CUT-02", "Cutting and preparation cell 2", STAGES[0], 16),
    ("M-FAB-01", "CNC fabrication cell 1", STAGES[1], 16),
    ("M-FAB-02", "CNC fabrication cell 2", STAGES[1], 16),
    ("M-ASM-01", "Electrical assembly station", STAGES[2], 16),
    ("M-TST-01", "Testing and finishing station", STAGES[3], 16),
]
MATERIAL_DEFS = [
    ("MAT-001", "Copper busbar", "kg", 12), ("MAT-002", "CRCA steel sheet", "sheet", 14),
    ("MAT-003", "Stainless steel fasteners", "pack", 8), ("MAT-004", "Polycarbonate insulation sheet", "sheet", 10),
    ("MAT-005", "Power contactor", "each", 18), ("MAT-006", "Molded case circuit breaker", "each", 21),
    ("MAT-007", "Miniature circuit breaker", "each", 16), ("MAT-008", "Copper control wire", "m", 9),
    ("MAT-009", "Terminal block", "each", 7), ("MAT-010", "DIN mounting rail", "m", 8),
    ("MAT-011", "Powder coating compound", "kg", 11), ("MAT-012", "Voltage sensing relay", "each", 16),
]
PRODUCTS = [
    ("PRD-001", "Motor Control Panel", FAMILIES[0], 5),
    ("PRD-002", "Distribution Board", FAMILIES[1], 4),
    ("PRD-003", "Circuit Breaker Assembly", FAMILIES[2], 3),
]
BOM_QTY = {
    "PRD-001": {"MAT-001": 8.0, "MAT-002": 2.0, "MAT-003": 1.0, "MAT-004": 1.0, "MAT-005": 3.0, "MAT-008": 18.0, "MAT-009": 12.0, "MAT-010": 2.0, "MAT-011": 1.2, "MAT-012": 2.0},
    "PRD-002": {"MAT-001": 5.0, "MAT-002": 1.5, "MAT-003": 1.0, "MAT-004": 1.0, "MAT-006": 2.0, "MAT-007": 8.0, "MAT-008": 10.0, "MAT-009": 14.0, "MAT-010": 2.5, "MAT-011": 0.8},
    "PRD-003": {"MAT-001": 2.0, "MAT-003": 0.5, "MAT-004": 0.3, "MAT-006": 1.0, "MAT-008": 2.0, "MAT-009": 3.0},
}
ELIGIBLE = {
    STAGES[0]: ["M-CUT-01", "M-CUT-02"], STAGES[1]: ["M-FAB-01", "M-FAB-02"],
    STAGES[2]: ["M-ASM-01"], STAGES[3]: ["M-TST-01"],
}
BASE_HOURS = {
    "PRD-001": [0.50, 0.80, 1.20, 0.35],
    "PRD-002": [0.40, 0.65, 0.90, 0.30],
    "PRD-003": [0.25, 0.35, 0.45, 0.20],
}


def write_csv(folder: Path, name: str, rows: list[dict]) -> None:
    """Write one non-empty table to CSV using its first row as the schema."""
    if not rows:
        raise ValueError(f"No rows for {name}")
    with (folder / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(seed: int = 20261107) -> dict[str, list[dict]]:
    """Build every factory table from a repeatable random seed."""
    rng = random.Random(seed)
    # Reference tables are intentionally small so the example remains easy to inspect.
    machines = [dict(machine_id=m, machine_name=n, production_stage=s,
                     capacity_hours_per_shift=c, shifts_per_working_day=SHIFTS_PER_DAY,
                     availability_start_day=1, availability_end_day=HORIZON_DAYS, status="available")
                for m, n, s, c in MACHINES]
    products = [dict(product_id=p, product_name=n, product_family=f,
                     route_stages="|".join(STAGES), standard_lot_size=lot,
                     unit="finished units", notes="Hypothetical product") for p, n, f, lot in PRODUCTS]
    materials = [dict(material_id=m, material_name=n, unit_of_measure=u,
                      nominal_lead_time_working_days=lead, supplier_id=f"SUP-{i:03}")
                 for i, (m, n, u, lead) in enumerate(MATERIAL_DEFS, 1)]
    bom = [dict(bom_id=f"BOM-{p[-3:]}-{m[-3:]}", product_id=p,
                material_id=m, quantity_per_finished_unit=q) for p, parts in BOM_QTY.items() for m, q in parts.items()]
    inventory = [dict(inventory_id=f"INV-{m[-3:]}", material_id=m,
                      available_quantity=round(rng.uniform(160, 520), 2), reserved_quantity=round(rng.uniform(5, 35), 2),
                      safety_stock_quantity=round(rng.uniform(30, 90), 2), warehouse_id="WH-PUNE-01", unit_of_measure=u)
                 for m, _, u, _ in MATERIAL_DEFS]
    orders = []
    for i in range(1, 26):
        p, name, family, lot = PRODUCTS[(i - 1) % len(PRODUCTS)]
        release = rng.randint(0, 4)
        orders.append(dict(order_id=f"ORD-{i:03}", product_id=p, product_family=family,
                           quantity=rng.randint(lot, lot * 4), priority=rng.randint(1, 5),
                           release_day=release + 1, due_day=rng.randint(max(2, release + 1), 5),
                           status="planned", completed_quantity=0, customer_region=rng.choice(["Maharashtra", "Gujarat", "Karnataka", "Tamil Nadu"])))
    routing = []
    for p, _, family, _ in PRODUCTS:
        for seq, stage in enumerate(STAGES, 1):
            routing.append(dict(routing_id=f"RT-{p[-3:]}-{seq}", product_id=p,
                                sequence=seq, production_stage=stage, eligible_machine_ids="|".join(ELIGIBLE[stage]),
                                processing_hours_per_unit=BASE_HOURS[p][seq-1], setup_hours=round(0.35 + 0.15 * seq, 2),
                                parallel_operation_allowed="false"))
    disruptions = []
    disruption_specs = {
        "machine_breakdown": [("machine_breakdown", "M-FAB-01", "", 2, 3, 0, 0)],
        "material_shortage": [("material_shortage", "", "MAT-001", 1, 3, 75, 0)],
        "demand_surge": [("demand_surge", "", "", 2, 2, 0, 0.35)],
        "combined": [("machine_breakdown", "M-FAB-01", "", 2, 3, 0, 0), ("material_shortage", "", "MAT-001", 1, 3, 75, 0), ("demand_surge", "", "", 2, 2, 0, 0.35)],
    }
    cases = []
    # Pair each scenario by index so cases can be compared using the same seed.
    for scenario in SCENARIOS:
        for idx in range(1, 31):
            case_seed = seed + idx
            case_id = f"{scenario[:3].upper()}-{idx:03}"
            dids = []
            for event_n, (kind, machine, material, start, end, withheld, surge) in enumerate(disruption_specs[scenario], 1):
                did = f"{case_id}-D{event_n}"
                dids.append(did)
                disruptions.append(dict(disruption_id=did, scenario=scenario,
                                        disruption_type=kind, affected_machine_id=machine, affected_material_id=material,
                                        start_day=start, end_day=end, withheld_quantity=withheld,
                                        demand_surge_fraction=surge, severity="high" if scenario == "combined" else "medium",
                                        description=f"{kind.replace('_', ' ').capitalize()} scenario event"))
            cases.append(dict(experiment_case_id=case_id, paired_index=idx,
                              scenario=scenario, random_seed=case_seed, base_order_set="BASE-25",
                              disruption_ids="|".join(dids), planning_horizon_working_days=HORIZON_DAYS,
                              pair_key=f"PAIR-{idx:03}"))
    return {"machines.csv": machines, "products.csv": products, "materials.csv": materials, "bom.csv": bom,
            "inventory.csv": inventory, "production_orders.csv": orders, "routing.csv": routing,
            "disruptions.csv": disruptions, "experiment_cases.csv": cases}


def generate(out: Path, seed: int = 20261107) -> None:
    """Generate CSV tables and the matching factory configuration file."""
    out.mkdir(parents=True, exist_ok=True)
    tables = build(seed)
    for filename, rows in tables.items():
        write_csv(out, filename, rows)
    config = {"factory_id": "IN-ELEC-01", "factory_description": "Hypothetical Indian industrial electrical components make-to-stock hybrid flow shop",
              "seed": seed, "currency": "INR", "timezone": "Asia/Kolkata", "planning_horizon_working_days": HORIZON_DAYS,
              "shifts_per_working_day": SHIFTS_PER_DAY, "hours_per_shift": SHIFT_HOURS,
              "planning_horizon_hours": HORIZON_HOURS, "production_stages": STAGES,
              "product_families": FAMILIES, "machine_count": len(MACHINES), "material_count": len(MATERIAL_DEFS),
              "baseline_production_order_count": 25, "disruption_scenarios": SCENARIOS,
              "experiment_cases_per_scenario": 30, "paired_experiment_case_count": 120,
              "case_seeds": "seed + paired_index; same paired_index across scenarios", "units_and_times": "Quantities use material-specific UOM; times in working hours/days.",
              "generator_scope": "Data generation only; no agent or scheduling engine."}
    (out / "factory_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def validate(folder: Path, seed: int) -> None:
    """Check generated tables, record relationships, and seed reproducibility."""
    expected = build(seed)
    loaded = {}
    for name in expected:
        with (folder / name).open(newline="", encoding="utf-8") as f:
            loaded[name] = list(csv.DictReader(f))
        if loaded[name] != [{k: str(v) for k, v in row.items()} for row in expected[name]]:
            raise ValueError(f"Generated file differs from seeded source data: {name}")
    # Validate keys and foreign-key relationships before accepting generated data.
    product_ids = {r["product_id"] for r in loaded["products.csv"]}
    material_ids = {r["material_id"] for r in loaded["materials.csv"]}
    machine_ids = {r["machine_id"] for r in loaded["machines.csv"]}
    assert len(loaded["production_orders.csv"]) == 25
    assert len(loaded["experiment_cases.csv"]) == 120
    assert len(loaded["machines.csv"]) == 6 and len(loaded["products.csv"]) == 3
    assert len(loaded["materials.csv"]) == 12
    assert all(int(r["quantity"]) > 0 for r in loaded["production_orders.csv"])
    assert all(float(r["quantity_per_finished_unit"]) > 0 for r in loaded["bom.csv"])
    assert all(float(r["available_quantity"]) > 0 and float(r["reserved_quantity"]) >= 0 for r in loaded["inventory.csv"])
    assert all(r["product_id"] in product_ids and r["material_id"] in material_ids for r in loaded["bom.csv"])
    assert all(r["product_id"] in product_ids for r in loaded["routing.csv"])
    assert all(set(r["eligible_machine_ids"].split("|")) <= machine_ids for r in loaded["routing.csv"])
    assert all(r["product_id"] in product_ids for r in loaded["production_orders.csv"])
    assert all(r["material_id"] in material_ids for r in loaded["inventory.csv"])
    for product_id in product_ids:
        product_routes = [r for r in loaded["routing.csv"] if r["product_id"] == product_id]
        assert [int(r["sequence"]) for r in product_routes] == [1, 2, 3, 4]
        assert [r["production_stage"] for r in product_routes] == STAGES
    assert all(r["affected_machine_id"] in machine_ids for r in loaded["disruptions.csv"] if r["affected_machine_id"])
    assert all(r["affected_material_id"] in material_ids for r in loaded["disruptions.csv"] if r["affected_material_id"])
    case_ids = {r["experiment_case_id"] for r in loaded["experiment_cases.csv"]}
    assert all(r["disruption_id"].rsplit("-D", 1)[0] in case_ids for r in loaded["disruptions.csv"])
    assert {r["scenario"] for r in loaded["experiment_cases.csv"]} == set(SCENARIOS)
    assert all(sum(c["scenario"] == scenario for c in loaded["experiment_cases.csv"]) == 30 for scenario in SCENARIOS)
    assert all("dataset_label" not in r for rows in loaded.values() for r in rows)
    reproduced = build(seed)
    assert reproduced == expected, "Same-seed generation is not reproducible"
    expected_hash = hashlib.sha256(json.dumps(reproduced, sort_keys=True).encode()).hexdigest()
    print(f"Validated {len(loaded)} CSVs: 6 machines, 3 products, 12 materials, {len(loaded['bom.csv'])} BOM lines, 25 orders, {len(loaded['routing.csv'])} routes, {len(loaded['disruptions.csv'])} disruption events, 120 cases. Seed {seed} reproducibility SHA-256: {expected_hash}")


def main() -> None:
    """Parse command-line options and run generation plus optional validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--out", type=Path, default=Path("dataset"))
    parser.add_argument("--validate", action="store_true", help="Validate the generated output and seed reproducibility")
    args = parser.parse_args()
    generate(args.out, args.seed)
    if args.validate:
        validate(args.out, args.seed)


if __name__ == "__main__":
    main()
