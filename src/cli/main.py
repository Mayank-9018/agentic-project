"""Command-line interface for the Agentic Production Scheduling system."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
import typer
from rich import print as rprint
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.agent import ProductionSchedulingAgent
from src.aps.adapter import DummyAPSAdapter
from src.aps.models import APSInput
from src.config import get_settings
from src.data.repository import FactoryDataRepository
from src.kg import get_knowledge_graph
from src.rag.store import ChromaStoreManager
from src.rag.tools import (
    get_rag_collection_status,
    retrieve_disruption_guidance,
    retrieve_machine_procedures,
    retrieve_planning_documents,
)
from src.tools import (
    EntityNotFoundError,
    ToolValidationError,
    check_alternate_capacity,
    find_affected_orders,
    get_disruption_details,
    get_machine_details,
    get_machine_status,
    get_material_inventory,
    get_routing_details,
)
from src.validation.validator import IndependentScheduleValidator

app = typer.Typer(
    name="sched-agent",
    help="Agentic AI Dynamic Production Scheduling CLI",
    add_completion=False,
)
console = Console()


@app.command()
def status() -> None:
    """Display system status, configuration, and factory overview."""
    settings = get_settings()
    dataset_path = settings.resolve_dataset_path()

    rprint("\n[bold cyan]=== Agentic Production Scheduling System Status ===[/bold cyan]\n")

    # Configuration Table
    cfg_table = Table(title="System & LLM Configuration", box=None)
    cfg_table.add_column("Property", style="bold green")
    cfg_table.add_column("Value", style="yellow")

    cfg_table.add_row("Gemini Model ID", settings.gemini_model_id)
    cfg_table.add_row(
        "Gemini API Key",
        "[green]Configured[/green]" if settings.is_gemini_configured() else "[dim yellow]Not Set (Offline mode available)[/dim yellow]"
    )
    cfg_table.add_row("Dataset Directory", str(dataset_path))
    cfg_table.add_row("Default Dispatch Rule", settings.default_schedule_rule)
    cfg_table.add_row("SQLite Checkpoints", str(settings.sqlite_db_path))
    cfg_table.add_row("Chroma Persistence", str(settings.chroma_persist_dir))
    cfg_table.add_row("Observability", "Enabled" if settings.enable_observability else "Disabled")
    console.print(cfg_table)
    rprint("")

    # Factory Data Overview
    if dataset_path.exists():
        repo = FactoryDataRepository(dataset_path)
        factory_cfg = repo.get_factory_config()
        machines = repo.get_machines()
        products = repo.get_products()
        orders = repo.get_production_orders()
        cases = repo.get_experiment_cases()

        f_table = Table(title="Factory Data Overview", box=None)
        f_table.add_column("Entity", style="bold blue")
        f_table.add_column("Count / Specification", style="magenta")

        f_table.add_row("Factory ID", factory_cfg.factory_id)
        f_table.add_row("Factory Description", factory_cfg.factory_description)
        f_table.add_row("Horizon", f"{factory_cfg.planning_horizon_working_days} days ({factory_cfg.planning_horizon_hours} hrs)")
        f_table.add_row("Production Stages", ", ".join(factory_cfg.production_stages))
        f_table.add_row("Active Machines", str(len(machines)))
        f_table.add_row("Products in Catalog", str(len(products)))
        f_table.add_row("Planned Production Orders", str(len(orders)))
        f_table.add_row("Disruption Experiment Cases", str(len(cases)))
        console.print(f_table)
    else:
        rprint(f"[bold red]Warning: Dataset directory not found at {dataset_path}[/bold red]")


@app.command()
def inspect_case(
    case_id: str = typer.Argument(..., help="Experiment Case ID (e.g., COM-001, MAC-001, SUR-001)")
) -> None:
    """Inspect a disruption experiment case and list impacted orders."""
    settings = get_settings()
    dataset_path = settings.resolve_dataset_path()
    repo = FactoryDataRepository(dataset_path)

    try:
        bundle = repo.get_case_bundle(case_id)
    except KeyError as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    case = bundle["case"]
    events = bundle["events"]
    affected_orders = bundle["affected_orders"]

    rprint(Panel(f"[bold]Case ID:[/bold] {case.experiment_case_id} | [bold]Scenario:[/bold] {case.scenario}\n{case.description}", title="Experiment Case"))

    # Disruptions Table
    d_table = Table(title="Disruption Events", box=None)
    d_table.add_column("Event ID", style="bold red")
    d_table.add_column("Type", style="cyan")
    d_table.add_column("Machine", style="yellow")
    d_table.add_column("Material", style="yellow")
    d_table.add_column("Days", style="white")
    d_table.add_column("Severity", style="magenta")

    for e in events:
        d_table.add_row(
            e.disruption_id,
            e.disruption_type,
            e.affected_machine_id or "-",
            e.affected_material_id or "-",
            f"Day {e.start_day}-{e.end_day}",
            e.severity,
        )
    console.print(d_table)
    rprint("")

    # Affected Orders Summary
    rprint(f"[bold green]Affected Orders Identified:[/bold green] {len(affected_orders)}")
    if affected_orders:
        o_table = Table(title="Impacted Orders", box=None)
        o_table.add_column("Order ID", style="bold")
        o_table.add_column("Product", style="cyan")
        o_table.add_column("Qty", style="magenta")
        o_table.add_column("Priority", style="yellow")
        o_table.add_column("Release/Due", style="white")

        for o in affected_orders[:10]:
            o_table.add_row(
                o.order_id,
                o.product_id,
                str(o.quantity),
                str(o.priority),
                f"Day {o.release_day} -> Day {o.due_day}",
            )
        console.print(o_table)
        if len(affected_orders) > 10:
            rprint(f"[dim]... and {len(affected_orders) - 10} more orders.[/dim]")


@app.command()
def run_baseline_aps(
    rule: str = typer.Option("Forward ASAP", help="Dispatch heuristic (Forward ASAP, Backward from Due Date, Minimize Setups)")
) -> None:
    """Run the APS adapter heuristic on baseline orders and print KPIs."""
    settings = get_settings()
    dataset_path = settings.resolve_dataset_path()
    adapter = DummyAPSAdapter(dataset_path)

    rprint(f"[cyan]Running APS heuristic with rule: [bold]{rule}[/bold]...[/cyan]")
    result = adapter.schedule(APSInput(rule=rule))

    kpis = result.kpis
    kpi_table = Table(title=f"APS Schedule KPIs ({rule})", box=None)
    kpi_table.add_column("KPI", style="bold green")
    kpi_table.add_column("Value", style="yellow")

    kpi_table.add_row("Total Operations Scheduled", str(result.operation_count))
    kpi_table.add_row("Fully Scheduled Orders", str(kpis.fully_scheduled_orders))
    kpi_table.add_row("On-Time Orders", f"[bold green]{kpis.on_time_orders}[/bold green]")
    kpi_table.add_row("Late Orders", f"[bold red]{kpis.late_orders}[/bold red]")
    kpi_table.add_row("Total Changeover Hours", f"{kpis.changeover_hours} h")
    kpi_table.add_row("Total Workload Hours", f"{kpis.total_load_hours} h")
    kpi_table.add_row("Average Resource Utilization", f"{kpis.average_utilization_pct}%")
    kpi_table.add_row("Bottleneck Resources", ", ".join(kpis.bottlenecks) or "None")

    console.print(kpi_table)


@app.command()
def validate_schedule(
    rule: str = typer.Option("Forward ASAP", help="Dispatch heuristic to evaluate")
) -> None:
    """Generate a schedule and audit it with the Independent Schedule Validator."""
    settings = get_settings()
    dataset_path = settings.resolve_dataset_path()
    adapter = DummyAPSAdapter(dataset_path)
    validator = IndependentScheduleValidator()

    rprint(f"[cyan]Generating schedule with rule: [bold]{rule}[/bold]...[/cyan]")
    result = adapter.schedule(APSInput(rule=rule))

    rprint("[cyan]Running independent constraint and feasibility validation...[/cyan]")
    report = validator.validate(result.schedule)

    status_str = "[bold green]PASSED[/bold green]" if report.is_valid else "[bold red]FAILED[/bold red]"
    rprint(Panel(f"Validation Outcome: {status_str}\nOperations Checked: {report.total_operations_checked}", title="Independent Schedule Validator"))

    v_table = Table(title="Constraint Audit Details", box=None)
    v_table.add_column("Constraint Category", style="bold")
    v_table.add_column("Violations", style="yellow")

    v_table.add_row("Machine Overlaps / Collisions", str(report.collision_count))
    v_table.add_row("Sequence / Precedence Violations", str(report.precedence_violation_count))
    v_table.add_row("Resource Eligibility Violations", str(report.eligibility_violation_count))
    v_table.add_row("Shift / Calendar Violations", str(report.calendar_violation_count))
    v_table.add_row("Late Operations", str(report.late_operation_count))

    console.print(v_table)

    if report.warnings:
        rprint(f"\n[dim yellow]Reported {len(report.warnings)} warnings (e.g. late deliveries under tight horizon).[/dim yellow]")


@app.command()
def simulate_human(
    case_id: str = typer.Argument(..., help="Experiment Case ID (e.g., COM-001)"),
    run_aps: bool = typer.Option(True, help="Include APS calculation in human simulation"),
) -> None:
    """Execute the existing human planner simulator to record baseline timings."""
    import sys
    settings = get_settings()
    dataset_path = settings.resolve_dataset_path()
    factory_dir = dataset_path.parent
    if str(factory_dir) not in sys.path:
        sys.path.insert(0, str(factory_dir))

    import human_planner_simulator

    rprint(f"[cyan]Running human planner simulation for case: [bold]{case_id}[/bold]...[/cyan]")
    case_data = human_planner_simulator.load_case(dataset_path, case_id)
    scheduler = human_planner_simulator.DemoAPSScheduler(dataset_path) if run_aps else None
    result = human_planner_simulator.run_case(case_data, scheduler=scheduler)

    rprint(Panel(
        f"Case: {result['case_id']}\nTotal Simulated Time: {result['experiment_elapsed_seconds']} seconds ({result['experiment_elapsed_seconds']/60:.1f} minutes)",
        title="Human Planner Timing Record"
    ))

    t_table = Table(title="Workflow Stage Durations", box=None)
    t_table.add_column("Stage", style="bold cyan")
    t_table.add_column("Status", style="green")
    t_table.add_column("Duration (s)", style="yellow")

    for entry in result["activity_log"]:
        t_table.add_row(entry["stage"], entry["status"], str(entry["duration_seconds"]))
    console.print(t_table)


@app.command()
def disruption_details(
    disruption_id: str = typer.Argument(..., help="Disruption identifier (e.g. MAC-001-D1, MAT-001-D1)")
) -> None:
    """Retrieve detailed information for a specific disruption event."""
    try:
        d = get_disruption_details(disruption_id)
    except (EntityNotFoundError, ToolValidationError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    rprint(Panel(
        f"[bold]Disruption ID:[/bold] {d.disruption_id}\n"
        f"[bold]Scenario:[/bold] {d.scenario} | [bold]Type:[/bold] {d.disruption_type} | [bold]Severity:[/bold] {d.severity}\n"
        f"{d.description}",
        title="Disruption Event Details"
    ))

    table = Table(box=None)
    table.add_column("Property", style="bold green")
    table.add_column("Value", style="yellow")
    table.add_row("Affected Machine", d.affected_machine_id or "None")
    table.add_row("Affected Material", d.affected_material_id or "None")
    table.add_row("Occurrence Window", f"Day {d.start_day} to Day {d.end_day} ({d.duration_days} working day(s))")
    table.add_row("Withheld Quantity", f"{d.withheld_quantity}" if d.withheld_quantity else "0")
    table.add_row("Demand Surge Fraction", f"+{d.demand_surge_fraction*100:.0f}%" if d.demand_surge_fraction else "0%")
    console.print(table)


@app.command()
def affected_orders(
    disruption_id: str = typer.Argument(..., help="Disruption identifier (e.g. MAC-001-D1, MAT-001-D1)")
) -> None:
    """Identify and explain all production orders impacted by a disruption."""
    try:
        report = find_affected_orders(disruption_id)
    except (EntityNotFoundError, ToolValidationError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    rprint(Panel(
        f"[bold]{report.summary}[/bold]\n"
        f"Affected Products: {', '.join(report.affected_product_ids)}",
        title=f"Impacted Orders Report ({report.disruption_id})"
    ))

    if not report.affected_orders:
        rprint("[green]No planned orders are impacted by this disruption.[/green]")
        return

    table = Table(title="Impacted Production Orders", box=None)
    table.add_column("Order ID", style="bold")
    table.add_column("Product", style="cyan")
    table.add_column("Qty", style="magenta")
    table.add_column("Prio", style="yellow")
    table.add_column("Due Day", style="white")
    table.add_column("Impact Reason", style="dim")

    for o in report.affected_orders:
        table.add_row(
            o.order_id,
            o.product_id,
            str(o.quantity),
            str(o.priority),
            f"Day {o.due_day}",
            o.impact_reason,
        )
    console.print(table)


@app.command()
def inventory(
    material_id: str = typer.Argument(..., help="Raw material identifier (e.g. MAT-001 to MAT-012)")
) -> None:
    """Query material stock position, clearly showing available, reserved, and safety stock."""
    try:
        inv = get_material_inventory(material_id)
    except (EntityNotFoundError, ToolValidationError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    status_tag = "[bold red]BELOW SAFETY STOCK[/bold red]" if inv.is_below_safety_stock else "[bold green]HEALTHY[/bold green]"
    rprint(Panel(
        f"[bold]{inv.material_name} ({inv.material_id})[/bold]\n"
        f"Warehouse: {inv.warehouse_id} | Supplier: {inv.supplier_id} | Lead Time: {inv.nominal_lead_time_days} days\n"
        f"Inventory Status: {status_tag}",
        title="Material Inventory Status"
    ))

    table = Table(box=None)
    table.add_column("Stock Metric", style="bold green")
    table.add_column("Quantity", style="yellow")
    table.add_row("Total Available Stock", f"{inv.available_quantity:.2f} {inv.unit_of_measure}")
    table.add_row("Reserved Stock (Allocated)", f"{inv.reserved_quantity:.2f} {inv.unit_of_measure}")
    table.add_row("Net Free Stock (Uncommitted)", f"[bold]{inv.free_quantity:.2f}[/bold] {inv.unit_of_measure}")
    table.add_row("Safety Stock Threshold", f"{inv.safety_stock_quantity:.2f} {inv.unit_of_measure}")
    console.print(table)


@app.command()
def routing(
    product_id: str = typer.Argument(..., help="Finished product identifier (e.g. PRD-001, PRD-002, PRD-003)")
) -> None:
    """Inspect product routing steps, process times, and eligible machine resources."""
    try:
        steps = get_routing_details(product_id)
    except (EntityNotFoundError, ToolValidationError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title=f"Manufacturing Routing for {product_id}", box=None)
    table.add_column("Seq", style="bold")
    table.add_column("Production Stage", style="cyan")
    table.add_column("Eligible Machines", style="yellow")
    table.add_column("Setup (h)", style="white")
    table.add_column("Run (h/unit)", style="magenta")
    table.add_column("Parallel Allowed", style="dim")

    for s in steps:
        table.add_row(
            str(s.sequence),
            s.production_stage,
            ", ".join(s.eligible_machine_ids),
            f"{s.setup_hours:.2f}",
            f"{s.processing_hours_per_unit:.2f}",
            "Yes" if s.parallel_operation_allowed else "No",
        )
    console.print(table)


@app.command()
def machine_details(
    machine_id: str = typer.Argument(..., help="Machine identifier (e.g. M-FAB-01, M-ASM-01)"),
    disruption_id: Optional[str] = typer.Option(None, help="Optional disruption ID to evaluate impact for"),
) -> None:
    """Inspect machine configuration, operational status, and evaluate alternate capacity."""
    try:
        m = get_machine_details(machine_id)
        status = get_machine_status(machine_id, disruption_id)
        alt_report = check_alternate_capacity(machine_id, disruption_id)
    except (EntityNotFoundError, ToolValidationError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    status_str = f"[bold green]{status.current_status.upper()}[/bold green]" if status.is_operational else f"[bold red]{status.current_status.upper()}[/bold red]"
    rprint(Panel(
        f"[bold]{m.machine_name} ({m.machine_id})[/bold]\n"
        f"Production Stage: {m.production_stage} | Operational Status: {status_str}\n"
        f"Status Note: {status.notes}",
        title="Machine Resource Profile"
    ))

    table = Table(title="Machine Configuration & Nominal Capacity", box=None)
    table.add_column("Parameter", style="bold green")
    table.add_column("Value", style="yellow")
    table.add_row("Shifts per Working Day", str(m.shifts_per_working_day))
    table.add_row("Nominal Daily Capacity", f"{m.nominal_daily_capacity_hours} hours/day")
    table.add_row("5-Day Horizon Working Limit", f"{m.total_horizon_capacity_hours} hours total")
    table.add_row("Availability Days", f"Day {m.availability_start_day} to Day {m.availability_end_day}")
    console.print(table)
    rprint("")

    # Alternate Capacity Evaluation
    rprint(Panel(
        f"[bold]{alt_report.summary}[/bold]\n\n"
        f"[dim]Data Limitation Notice: {alt_report.data_limitations}[/dim]",
        title=f"Alternate Capacity Evaluation for {m.production_stage}"
    ))

    if alt_report.alternate_machines:
        alt_table = Table(title="Alternate Machines in Same Stage", box=None)
        alt_table.add_column("Machine ID", style="bold")
        alt_table.add_column("Eligible?", style="cyan")
        alt_table.add_column("Available?", style="magenta")
        alt_table.add_column("Daily Cap", style="yellow")
        alt_table.add_column("Status / Notes", style="dim")

        for alt in alt_report.alternate_machines:
            alt_table.add_row(
                alt.machine_id,
                "[green]Yes[/green]" if alt.is_eligible else "[red]No[/red]",
                "[green]Yes[/green]" if alt.is_available else "[red]No[/red]",
                f"{alt.estimated_daily_capacity_hours}h",
                alt.status_notes,
            )
        console.print(alt_table)


# ==============================================================================
# Knowledge Graph (NetworkX) Commands
# ==============================================================================

@app.command()
def kg_build(
    format: str = typer.Option("json", help="Serialization format: 'json' (default) or 'graphml'"),
    force: bool = typer.Option(True, help="Force rebuild from scratch"),
) -> None:
    """Construct the factory Knowledge Graph using NetworkX and save it locally."""
    rprint(f"[cyan]Building factory Knowledge Graph from master datasets...[/cyan]")
    kg = get_knowledge_graph()
    meta = kg.build(force_rebuild=force)
    saved_path = kg.save(format=format)

    rprint(Panel(
        f"[bold green]Knowledge Graph Built & Persisted Successfully[/bold green]\n"
        f"Saved Location: {saved_path}\n"
        f"Scale: {meta.node_count} nodes, {meta.edge_count} directed edges\n"
        f"Factory ID: {meta.factory_id} | Timestamp: {meta.built_at}",
        title="Knowledge Graph Status"
    ))

    # Entity breakdown table
    e_table = Table(title="Entities (Nodes) in Knowledge Graph", box=None)
    e_table.add_column("Entity Type", style="bold cyan")
    e_table.add_column("Count", style="yellow")
    for etype, count in sorted(meta.entity_counts.items(), key=lambda x: -x[1]):
        e_table.add_row(etype, str(count))
    console.print(e_table)
    rprint("")

    # Relationship breakdown table
    r_table = Table(title="Relationships (Directed Edges) in Knowledge Graph", box=None)
    r_table.add_column("Relationship Type", style="bold green")
    r_table.add_column("Count", style="magenta")
    for rel, count in sorted(meta.relationship_counts.items(), key=lambda x: -x[1]):
        r_table.add_row(rel, str(count))
    console.print(r_table)


@app.command()
def kg_status() -> None:
    """Inspect the status and metadata of the local NetworkX Knowledge Graph."""
    kg = get_knowledge_graph()
    status_report = kg.status()

    rprint("\n[bold cyan]=== Factory Knowledge Graph Status ===[/bold cyan]\n")
    table = Table(box=None)
    table.add_column("Property", style="bold green")
    table.add_column("Value", style="yellow")

    table.add_row("Graph In-Memory", "[green]Loaded[/green]" if status_report.is_built else "[dim]Not in memory[/dim]")
    table.add_row("Persisted to Disk", f"[green]Yes ({status_report.graph_path})[/green]" if status_report.is_persisted else "[yellow]No local file[/yellow]")
    table.add_row("Total Node Count", str(status_report.node_count))
    table.add_row("Total Edge Count", str(status_report.edge_count))

    if status_report.metadata:
        table.add_row("Factory Origin", status_report.metadata.factory_id)
        table.add_row("Last Built At", status_report.metadata.built_at)
        table.add_row("Source Dataset", status_report.metadata.source_dataset_path)

    console.print(table)


@app.command()
def kg_machine(
    machine_id: str = typer.Argument(..., help="Machine identifier (e.g. M-FAB-01, M-ASM-01)")
) -> None:
    """Trace topological impact of a machine on routing operations, products, and orders."""
    kg = get_knowledge_graph()
    try:
        res = kg.query_machine_impact(machine_id)
    except (EntityNotFoundError, ToolValidationError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    rprint(Panel(
        f"[bold]{res.summary}[/bold]",
        title=f"Machine Impact Analysis ({res.machine_id})"
    ))

    # Requiring operations
    if res.requiring_operations:
        op_table = Table(title="Routing Operations Requiring this Machine", box=None)
        op_table.add_column("Operation", style="bold cyan")
        op_table.add_column("Product", style="yellow")
        op_table.add_column("Stage", style="white")
        op_table.add_column("Setup (h)", style="magenta")
        op_table.add_column("Run (h/unit)", style="magenta")
        for op in res.requiring_operations:
            op_table.add_row(
                op["operation_id"],
                op["product_id"],
                op["stage"],
                f"{op['setup_hours']:.2f}",
                f"{op['run_hours_per_unit']:.2f}",
            )
        console.print(op_table)
        rprint("")

    # Affected orders
    if res.affected_orders:
        o_table = Table(title=f"Affected Production Orders ({len(res.affected_orders)} total)", box=None)
        o_table.add_column("Order ID", style="bold")
        o_table.add_column("Product", style="cyan")
        o_table.add_column("Qty", style="magenta")
        o_table.add_column("Priority", style="yellow")
        o_table.add_column("Due Day", style="white")
        for o in res.affected_orders[:10]:
            o_table.add_row(o["order_id"], o["product_id"], str(o["quantity"]), str(o["priority"]), f"Day {o['due_day']}")
        console.print(o_table)
        if len(res.affected_orders) > 10:
            rprint(f"[dim]... and {len(res.affected_orders) - 10} more orders.[/dim]")


@app.command()
def kg_material(
    material_id: str = typer.Argument(..., help="Material identifier (e.g. MAT-001, MAT-002)")
) -> None:
    """Analyze BOM dependencies, supplier sourcing, and downstream order demand for a material."""
    kg = get_knowledge_graph()
    try:
        res = kg.query_material_dependencies(material_id)
    except (EntityNotFoundError, ToolValidationError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    rprint(Panel(
        f"[bold]{res.summary}[/bold]",
        title=f"Material Dependency Analysis ({res.material_id})"
    ))

    # Products requiring
    p_table = Table(title="Products Requiring this Material via BOM", box=None)
    p_table.add_column("Product ID", style="bold cyan")
    p_table.add_column("Name", style="white")
    p_table.add_column("BOM Qty per Unit", style="yellow")
    for p in res.dependent_products:
        p_table.add_row(p["product_id"], p["product_name"], f"{p['quantity_per_finished_unit']} {res.unit_of_measure}")
    console.print(p_table)
    rprint("")

    # Demanding orders
    o_table = Table(title=f"Orders Demanding this Material (Total: {res.total_demanded_quantity} {res.unit_of_measure})", box=None)
    o_table.add_column("Order ID", style="bold")
    o_table.add_column("Product", style="cyan")
    o_table.add_column("Order Qty", style="magenta")
    o_table.add_column("Material Demanded", style="yellow")
    o_table.add_column("Due Day", style="white")
    for o in res.dependent_orders[:10]:
        o_table.add_row(o["order_id"], o["product_id"], str(o["order_quantity"]), f"{o['material_demanded']} {res.unit_of_measure}", f"Day {o['due_day']}")
    console.print(o_table)
    if len(res.dependent_orders) > 10:
        rprint(f"[dim]... and {len(res.dependent_orders) - 10} more orders.[/dim]")


@app.command()
def kg_product(
    product_id: str = typer.Argument(..., help="Product identifier (e.g. PRD-001, PRD-002, PRD-003)")
) -> None:
    """Inspect full product architecture: required materials, routing sequence, machines, and orders."""
    kg = get_knowledge_graph()
    try:
        res = kg.query_product_dependencies(product_id)
    except (EntityNotFoundError, ToolValidationError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    rprint(Panel(
        f"[bold]{res.summary}[/bold]\n"
        f"Product Name: {res.product_name} | Family: {res.product_family} | Std Lot Size: {res.standard_lot_size}",
        title=f"Product Architectural Footprint ({res.product_id})"
    ))

    # Required materials
    m_table = Table(title="Bill of Materials", box=None)
    m_table.add_column("Material ID", style="bold cyan")
    m_table.add_column("Name", style="white")
    m_table.add_column("Qty / Unit", style="yellow")
    m_table.add_column("Supplier", style="magenta")
    for m in res.required_materials:
        m_table.add_row(m["material_id"], m["material_name"], f"{m['quantity_per_unit']} {m['unit_of_measure']}", m["supplier_id"])
    console.print(m_table)
    rprint("")

    # Routing stages
    r_table = Table(title="Sequential Routing Stages & Eligible Machines", box=None)
    r_table.add_column("Seq", style="bold")
    r_table.add_column("Production Stage", style="cyan")
    r_table.add_column("Eligible Machines", style="yellow")
    r_table.add_column("Setup (h)", style="magenta")
    r_table.add_column("Run (h/unit)", style="magenta")
    for r in res.routing_operations:
        r_table.add_row(
            str(r["sequence"]),
            r["stage"],
            ", ".join(r["eligible_machines"]),
            f"{r['setup_hours']:.2f}",
            f"{r['run_hours_per_unit']:.2f}",
        )
    console.print(r_table)


@app.command()
def kg_order(
    order_id: str = typer.Argument(..., help="Production order identifier (e.g. ORD-001, ORD-002)")
) -> None:
    """Trace multi-hop structural footprint for a production order."""
    kg = get_knowledge_graph()
    try:
        res = kg.query_order_dependencies(order_id)
    except (EntityNotFoundError, ToolValidationError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    rprint(Panel(
        f"[bold]{res.summary}[/bold]\n"
        f"Product: {res.product_name} ({res.product_id}) | Qty: {res.quantity} | Due: Day {res.due_day} | Priority: {res.priority}",
        title=f"Order Multi-Hop Footprint ({res.order_id})"
    ))

    # Materials scaled to order
    m_table = Table(title="Scaled Material Requirements", box=None)
    m_table.add_column("Material", style="bold cyan")
    m_table.add_column("Name", style="white")
    m_table.add_column("Total Needed", style="yellow")
    for m in res.required_materials:
        m_table.add_row(m["material_id"], m["material_name"], f"{m['quantity_needed']} {m['unit_of_measure']}")
    console.print(m_table)
    rprint("")

    # Operations
    o_table = Table(title="Order Operation Execution Sequence", box=None)
    o_table.add_column("Operation", style="bold")
    o_table.add_column("Stage", style="cyan")
    o_table.add_column("Eligible Machines", style="yellow")
    o_table.add_column("Work Hours", style="magenta")
    for op in res.routing_operations:
        o_table.add_row(
            op["operation_id"],
            op["stage"],
            ", ".join(op["eligible_machines"]),
            f"{op['required_processing_hours']}h",
        )
    console.print(o_table)


@app.command()
def kg_disruption(
    disruption_id: str = typer.Argument(..., help="Disruption identifier (e.g. MAC-001-D1, MAT-001-D1)")
) -> None:
    """Trace multi-hop disruption propagation paths and downstream impact explanations."""
    kg = get_knowledge_graph()
    try:
        res = kg.query_disruption_impact(disruption_id)
    except (EntityNotFoundError, ToolValidationError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    rprint(Panel(
        f"[bold]{res.summary}[/bold]\n"
        f"Target: {res.target_entity_id} ({res.target_entity_type}) | Window: Day {res.start_day}-{res.end_day} | Severity: {res.severity}",
        title=f"Disruption Propagation Analysis ({res.disruption_id})"
    ))

    # Representative Paths
    p_table = Table(title="Topological Propagation Paths", box=None)
    p_table.add_column("Path", style="dim cyan")
    for p in res.relationship_paths:
        p_table.add_row(p)
    console.print(p_table)
    rprint("")

    # Explanations
    e_table = Table(title=f"Impact Explanations ({len(res.explanations)} total)", box=None)
    e_table.add_column("Order Impact Rationale", style="yellow")
    for exp in res.explanations[:10]:
        e_table.add_row(exp)
    console.print(e_table)
    if len(res.explanations) > 10:
        rprint(f"[dim]... and {len(res.explanations) - 10} more affected orders.[/dim]")


# ==============================================================================
# RAG Layer Commands (Milestone 4)
# ==============================================================================


@app.command()
def rag_ingest(
    directory: str = typer.Option("data/documents", "--dir", "-d", help="Directory containing documents to ingest"),
    reset: bool = typer.Option(False, "--reset", help="Wipe existing vector collection before ingesting"),
) -> None:
    """Ingest procedural documents, SOPs, and policies into the local ChromaDB vector store."""
    store = ChromaStoreManager()
    if reset:
        rprint("[yellow]Resetting existing ChromaDB vector collection...[/yellow]")
        store.reset_collection()

    rprint(f"[cyan]Scanning and ingesting documents from:[/cyan] [bold]{directory}[/bold]")
    result = store.ingest_directory(directory)

    rprint(f"[bold green]Ingestion complete![/bold green]")
    rprint(f"Files processed: [bold]{result['ingested_files']}[/bold]")
    rprint(f"Chunks added: [bold]{result['total_chunks_added']}[/bold]")
    rprint(f"Duplicates skipped: [bold]{result['skipped_chunks']}[/bold]")


@app.command()
def rag_status() -> None:
    """Display persistent ChromaDB vector store statistics, indexed documents, and embedding model."""
    status = get_rag_collection_status()

    rprint("\n[bold cyan]=== Local ChromaDB RAG Vector Store Status ===[/bold cyan]\n")

    table = Table(title="RAG Store Details", box=None)
    table.add_column("Property", style="bold green")
    table.add_column("Value", style="yellow")

    table.add_row("Collection Name", status.collection_name)
    table.add_row("Persist Directory", status.persist_directory)
    table.add_row("Embedding Model", status.embedding_model_name)
    table.add_row("Total Indexed Chunks", str(status.total_chunks))
    table.add_row("Total Unique Documents", str(status.total_documents))
    table.add_row("Is Empty", str(status.is_empty))
    console.print(table)
    rprint("")

    if status.document_titles:
        doc_table = Table(title="Indexed Document Manifest", box=None)
        doc_table.add_column("#", style="dim")
        doc_table.add_column("Document Title", style="bold cyan")
        for idx, title in enumerate(status.document_titles, start=1):
            doc_table.add_row(str(idx), title)
        console.print(doc_table)
    else:
        rprint("[yellow]No documents currently indexed. Run 'sched-agent rag-ingest' to populate.[/yellow]")


@app.command()
def rag_search(
    query: str = typer.Argument(..., help="Natural language query for semantic retrieval"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Maximum passages to retrieve"),
    threshold: float = typer.Option(0.25, "--threshold", "-t", help="Minimum relevance threshold (0.0 to 1.0)"),
) -> None:
    """Perform semantic search across all indexed factory documents."""
    result = retrieve_planning_documents(query=query, top_k=top_k, relevance_threshold=threshold)

    rprint(f"\n[bold cyan]Query:[/bold cyan] {result.query}")
    rprint(f"[dim]{result.message}[/dim]\n")

    if not result.passages:
        rprint("[yellow]No matching procedural guidance found.[/yellow]")
        return

    for idx, p in enumerate(result.passages, start=1):
        synthetic_badge = "[bold red](SYNTHETIC DEMO)[/bold red] " if p.is_synthetic else ""
        title_str = f"{idx}. {synthetic_badge}{p.document_title} - Section: {p.section or 'General'} (Score: {p.score:.3f})"
        content = (
            f"[dim]Source: {p.source_path} | Page: {p.page_number or 'N/A'} | Distance: {p.distance:.4f}[/dim]\n\n"
            f"{p.text}"
        )
        rprint(Panel(content, title=title_str))


@app.command()
def rag_machine(
    machine_id: str = typer.Argument(..., help="Machine ID (e.g. M-CUT-01, M-ASM-02)"),
    query: Optional[str] = typer.Option(None, "--query", "-q", help="Optional query context"),
    top_k: int = typer.Option(3, "--top-k", "-k", help="Number of passages to return"),
) -> None:
    """Retrieve operational procedures, manuals, and recovery guidelines for a specific machine."""
    result = retrieve_machine_procedures(machine_id=machine_id, query=query, top_k=top_k)

    rprint(f"\n[bold cyan]Machine Procedure Guidance for:[/bold cyan] [bold yellow]{machine_id}[/bold yellow]")
    rprint(f"[dim]{result.message}[/dim]\n")

    if not result.passages:
        rprint(f"[yellow]No procedural documents found matching machine {machine_id}.[/yellow]")
        return

    for idx, p in enumerate(result.passages, start=1):
        synthetic_badge = "[bold red](SYNTHETIC DEMO)[/bold red] " if p.is_synthetic else ""
        title_str = f"{idx}. {synthetic_badge}{p.document_title} (Score: {p.score:.3f})"
        rprint(Panel(f"[dim]Section: {p.section or 'N/A'}[/dim]\n\n{p.text}", title=title_str))


@app.command()
def rag_disruption(
    disruption_type: str = typer.Argument(..., help="Disruption category (e.g. machine_breakdown, material_shortage)"),
    query: Optional[str] = typer.Option(None, "--query", "-q", help="Optional query context"),
    top_k: int = typer.Option(3, "--top-k", "-k", help="Number of passages to return"),
) -> None:
    """Retrieve escalation and mitigation policies for a specific disruption category."""
    result = retrieve_disruption_guidance(disruption_type=disruption_type, query=query, top_k=top_k)

    rprint(f"\n[bold cyan]Disruption Resolution Guidance for:[/bold cyan] [bold yellow]{disruption_type}[/bold yellow]")
    rprint(f"[dim]{result.message}[/dim]\n")

    if not result.passages:
        rprint(f"[yellow]No guidance documents found for disruption {disruption_type}.[/yellow]")
        return

    for idx, p in enumerate(result.passages, start=1):
        synthetic_badge = "[bold red](SYNTHETIC DEMO)[/bold red] " if p.is_synthetic else ""
        title_str = f"{idx}. {synthetic_badge}{p.document_title} (Score: {p.score:.3f})"
        rprint(Panel(f"[dim]Section: {p.section or 'N/A'}[/dim]\n\n{p.text}", title=title_str))


# ==============================================================================
# LangGraph Agent Commands (Milestone 5)
# ==============================================================================


@app.command()
def agent_investigate(
    disruption_id: str = typer.Argument(..., help="Disruption identifier (e.g. MAC-001-D1, MAT-001-D1)"),
    max_iterations: int = typer.Option(4, "--max-iterations", "-i", help="Maximum investigation reasoning iterations"),
    max_tool_calls: int = typer.Option(10, "--max-tool-calls", "-t", help="Maximum tool calls allowed"),
    thread_id: Optional[str] = typer.Option(None, "--thread-id", help="Optional persistent investigation thread ID"),
) -> None:
    """Run autonomous LangGraph agent investigation for a factory disruption."""
    rprint(f"\n[bold cyan]=== Launching Autonomous LangGraph Investigation for {disruption_id} ===[/bold cyan]\n")

    agent = ProductionSchedulingAgent(
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
    )
    res = agent.run_investigation(disruption_id=disruption_id, investigation_id=thread_id)

    inv_id = res.get("investigation_id")
    status = res.get("status")
    tool_hist = res.get("tool_history", [])
    evidence = res.get("evidence_items", [])
    assessment = res.get("impact_assessment") or {}
    proposal = res.get("aps_proposal") or {}

    # Header Panel
    status_color = "green" if status == "COMPLETED" else "yellow"
    rprint(Panel(
        f"Investigation ID: [bold]{inv_id}[/bold]\n"
        f"Workflow Status: [bold {status_color}]{status}[/bold {status_color}]\n"
        f"Reasoning Iterations: {res.get('iteration', 1)}/{max_iterations} | Tool Calls Executed: {res.get('tool_call_count', 0)}/{max_tool_calls}\n"
        f"Disruption Summary: {assessment.get('disruption_summary', 'N/A')}",
        title="Agent Investigation Summary"
    ))

    # Executed Tools Table
    t_table = Table(title="Executed Investigation Tools", box=None)
    t_table.add_column("#", style="dim")
    t_table.add_column("Tool Name", style="bold cyan")
    t_table.add_column("Iteration", style="magenta")
    t_table.add_column("Arguments", style="yellow")
    for idx, t in enumerate(tool_hist, start=1):
        t_table.add_row(str(idx), t.get("tool_name", ""), str(t.get("iteration", "")), json.dumps(t.get("arguments", {})))
    console.print(t_table)
    rprint("")

    # Evidence Items Table
    e_table = Table(title=f"Collected Verifiable Evidence ({len(evidence)} items)", box=None)
    e_table.add_column("Source Type", style="bold green")
    e_table.add_column("Source Name", style="cyan")
    e_table.add_column("Verified Claim", style="yellow")
    for ev in evidence:
        badge = "[bold green][CONFIRMED FACT][/bold green]" if ev.get("is_confirmed_fact") else f"[{ev.get('source_type')}]"
        e_table.add_row(badge, ev.get("source_name", ""), ev.get("claim", ""))
    console.print(e_table)
    rprint("")

    # Impact Assessment Panel
    rprint(Panel(
        f"[bold]Confirmed Affected Machines:[/bold] {', '.join(assessment.get('confirmed_affected_machines', [])) or 'None'}\n"
        f"[bold]Potentially Affected Orders:[/bold] {len(assessment.get('potentially_affected_orders', []))} orders ({assessment.get('potentially_affected_orders', [])[:5]}...)\n"
        f"[bold]Affected Product Families:[/bold] {', '.join(assessment.get('affected_products', [])) or 'None'}\n"
        f"[bold]Material & Capacity Risks:[/bold]\n  - " + "\n  - ".join(assessment.get('material_risks', []) + assessment.get('capacity_risks', []) or ['None identified'] ) + "\n\n"
        f"[bold]Unresolved Uncertainties:[/bold]\n  - " + "\n  - ".join(assessment.get('uncertainties', []) or ['None']),
        title="Structured Impact Assessment"
    ))

    # APS Proposal Panel
    rule = proposal.get("recommended_rule", "Forward ASAP")
    rprint(Panel(
        f"[bold]Target Disruption Reference:[/bold] {proposal.get('disruption_reference')}\n"
        f"[bold]Recommended Dispatch Rule:[/bold] [bold yellow]{rule}[/bold yellow]\n"
        f"[bold]Candidate Orders for Reschedule:[/bold] {len(proposal.get('relevant_affected_orders', []))} orders\n"
        f"[bold]Ready for APS Adapter:[/bold] {proposal.get('ready_for_aps')} | [bold red]Human Approval Required: {proposal.get('human_approval_required')}[/bold red]\n"
        f"[dim]Note: This is an advisory proposal only. Production schedule modification is NOT automatically executed.[/dim]",
        title="Structured APS Scheduling Proposal"
    ))


@app.command()
def agent_status(
    investigation_id: str = typer.Argument(..., help="Investigation thread ID (e.g. inv-abc12345)"),
) -> None:
    """Inspect persisted investigation state and history from SQLite checkpoints."""
    agent = ProductionSchedulingAgent()
    state = agent.get_investigation_state(investigation_id)

    if not state:
        rprint(f"[bold red]Error:[/bold red] Investigation '{investigation_id}' not found in SQLite checkpoint store.")
        raise typer.Exit(code=1)

    rprint(f"\n[bold cyan]=== Checkpoint State for Investigation {investigation_id} ===[/bold cyan]\n")
    rprint(f"Status: [bold green]{state.get('status')}[/bold green]")
    rprint(f"Disruption ID: [yellow]{state.get('disruption_id')}[/yellow]")
    rprint(f"Iterations: {state.get('iteration', 1)} | Tool Calls: {state.get('tool_call_count', 0)}")
    rprint(f"Tools Executed: {[t.get('tool_name') for t in state.get('tool_history', [])]}")
    rprint(f"Evidence Count: {len(state.get('evidence_items', []))}")


@app.command()
def agent_resume(
    investigation_id: str = typer.Argument(..., help="Investigation thread ID to resume"),
) -> None:
    """Resume an existing investigation thread from its SQLite checkpoint."""
    agent = ProductionSchedulingAgent()
    state = agent.get_investigation_state(investigation_id)

    if not state:
        rprint(f"[bold red]Error:[/bold red] Investigation '{investigation_id}' not found in SQLite checkpoint store.")
        raise typer.Exit(code=1)

    disruption_id = state["disruption_id"]
    rprint(f"[cyan]Resuming investigation thread:[/cyan] [bold]{investigation_id}[/bold] for disruption [yellow]{disruption_id}[/yellow]")
    res = agent.run_investigation(disruption_id=disruption_id, investigation_id=investigation_id)
    rprint(f"[bold green]Resumption complete. Final status:[/bold green] {res.get('status')}")


if __name__ == "__main__":
    app()
