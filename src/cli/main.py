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

from src.aps.adapter import DummyAPSAdapter
from src.aps.models import APSInput
from src.config import get_settings
from src.data.repository import FactoryDataRepository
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


if __name__ == "__main__":
    app()
