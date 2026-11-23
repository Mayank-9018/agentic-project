"""Native desktop APS demonstration using the synthetic factory master data."""
from __future__ import annotations

import argparse
import csv
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

HOURS_PER_WORKDAY = 24
WORKING_HOURS_PER_DAY = 16
PLANNING_DAYS = 5
TIMELINE_HOURS = HOURS_PER_WORKDAY * PLANNING_DAYS
MACHINE_ROWS = {
    "M-CUT-01": "Cutting & Prep",
    "M-FAB-01": "CNC Fabrication",
    "M-ASM-01": "Assembly",
    "M-TST-01": "Testing & Finish",
}
SCHEDULE_RULES = ("Forward ASAP", "Backward from Due Date", "Minimize Setups")
FAMILY_COLORS = {"motor_control_panel": "#6ca6cd", "distribution_board": "#78b77a",
                 "circuit_breaker_assembly": "#d6a45d"}


def read_csv(folder: Path, name: str) -> list[dict[str, str]]:
    """Read one UTF-8 CSV table as rows keyed by its header names."""
    with (folder / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_data(folder: Path) -> dict[str, list[dict[str, str]]]:
    """Load only master data used by basic APS planning; disruptions are excluded."""
    table_names = ("machines", "products", "production_orders", "routing", "bom", "materials", "inventory")
    return {name: read_csv(folder, f"{name}.csv") for name in table_names}


def _working_start(hour: float) -> float:
    """Move a calendar-hour value to the next working time (00:00–16:00)."""
    hour = max(0.0, hour)
    day, within_day = divmod(hour, HOURS_PER_WORKDAY)
    return day * HOURS_PER_WORKDAY + within_day if within_day < WORKING_HOURS_PER_DAY else (day + 1) * HOURS_PER_WORKDAY


def _add_working_hours(start: float, duration: float) -> float:
    """Advance by working hours while skipping the eight-hour daily break."""
    current = _working_start(start)
    remaining = duration
    while remaining > 0:
        day = int(current // HOURS_PER_WORKDAY)
        day_end = day * HOURS_PER_WORKDAY + WORKING_HOURS_PER_DAY
        available_today = max(0.0, day_end - current)
        if remaining <= available_today:
            return current + remaining
        remaining -= available_today
        current = (day + 1) * HOURS_PER_WORKDAY
    return current


def _subtract_working_hours(deadline: float, duration: float) -> float:
    """Move backward by working hours while skipping daily non-working breaks."""
    current = max(0.0, deadline)
    remaining = duration
    while remaining > 0:
        if current <= 0:
            return 0.0
        day, within_day = divmod(current, HOURS_PER_WORKDAY)
        if within_day > WORKING_HOURS_PER_DAY:
            current = day * HOURS_PER_WORKDAY + WORKING_HOURS_PER_DAY
            continue
        if within_day == 0:
            current = max(0.0, (day - 1) * HOURS_PER_WORKDAY + WORKING_HOURS_PER_DAY)
            continue
        available_today = within_day
        if remaining <= available_today:
            return current - remaining
        remaining -= available_today
        current = max(0.0, (day - 1) * HOURS_PER_WORKDAY + WORKING_HOURS_PER_DAY)
    return current


def _earliest_gap(intervals: list[tuple[float, float]], ready: float, duration: float) -> float:
    """Find the earliest non-overlapping start time in one machine calendar."""
    candidate = _working_start(ready)
    for start, end in sorted(intervals):
        finish = _add_working_hours(candidate, duration)
        if finish <= start or candidate >= end:
            continue
        candidate = _working_start(end)
    return candidate


def _latest_gap(intervals: list[tuple[float, float]], deadline: float, duration: float) -> float:
    """Find the latest non-overlapping operation start that finishes by a deadline."""
    limit = deadline
    # Each collision should move the deadline before one occupied interval.
    # Bound retries as a guard against floating-point boundary cases.
    for _ in range(len(intervals) + 2):
        if limit < 0:
            break
        candidate = _subtract_working_hours(limit, duration)
        finish = _add_working_hours(candidate, duration)
        conflict = next(((start, end) for start, end in sorted(intervals)
                         if candidate < end and finish > start), None)
        if conflict is None:
            return candidate
        if conflict[0] <= 0 or limit <= 0 or conflict[0] >= limit:
            return _earliest_gap(intervals, 0.0, duration)
        limit = conflict[0]
    return _earliest_gap(intervals, 0.0, duration)


def _route_machine(route: dict[str, str]) -> str:
    """Map dataset alternatives to one of the four visible finite resources."""
    eligible = route["eligible_machine_ids"].split("|")
    for candidate in eligible:
        if candidate in MACHINE_ROWS:
            return candidate
    raise ValueError(f"No visible machine is eligible for {route['production_stage']}")


def build_schedule(data: dict[str, list[dict[str, str]]], rule: str = "Forward ASAP",
                   order_ids: set[str] | None = None,
                   machine_overrides: dict[tuple[str, int], str] | None = None) -> list[dict[str, Any]]:
    """Build a finite-capacity, four-stage schedule using the chosen dispatch rule.

    Setup time is the route setup value when product family changes on a machine,
    and zero for consecutive same-family work. This is a compact demo setup matrix.
    """
    if rule not in SCHEDULE_RULES:
        raise ValueError(f"Unknown scheduling rule: {rule}")
    products = {row["product_id"]: row for row in data["products"]}
    routes_by_product: dict[str, list[dict[str, str]]] = {}
    for route in data["routing"]:
        routes_by_product.setdefault(route["product_id"], []).append(route)
    orders = [row for row in data["production_orders"] if order_ids is None or row["order_id"] in order_ids]
    if rule == "Minimize Setups":
        orders.sort(key=lambda row: (row["product_family"], -int(row["priority"]), int(row["due_day"]), row["order_id"]))
    else:
        orders.sort(key=lambda row: (-int(row["priority"]), int(row["due_day"]), row["order_id"]))

    machine_overrides = machine_overrides or {}
    calendars: dict[str, list[tuple[float, float]]] = {machine: [] for machine in MACHINE_ROWS}
    last_family: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    if rule == "Backward from Due Date":
        # Reverse dispatch order so tighter due dates reserve machine time first.
        orders.sort(key=lambda row: (int(row["due_day"]), -int(row["priority"]), row["order_id"]))

    for order in orders:
        product = products[order["product_id"]]
        routes = sorted(routes_by_product[order["product_id"]], key=lambda row: int(row["sequence"]))
        quantity = int(order["quantity"])
        release_hour = (int(order["release_day"]) - 1) * HOURS_PER_WORKDAY
        due_hour = int(order["due_day"]) * HOURS_PER_WORKDAY - 8
        predecessor_end = release_hour
        deadline = due_hour
        route_order = list(reversed(routes)) if rule == "Backward from Due Date" else routes
        for route in route_order:
            machine = machine_overrides.get((order["order_id"], int(route["sequence"])), _route_machine(route))
            if machine not in route["eligible_machine_ids"].split("|"):
                raise ValueError(f"{machine} is not eligible for {order['order_id']} stage {route['production_stage']}")
            family = order["product_family"]
            setup = float(route["setup_hours"]) if last_family.get(machine) != family else 0.0
            run = quantity * float(route["processing_hours_per_unit"])
            duration = setup + run
            if rule == "Backward from Due Date":
                candidate = _latest_gap(calendars[machine], deadline, duration)
                end = _add_working_hours(candidate, duration)
                deadline = candidate
            else:
                candidate = _earliest_gap(calendars[machine], predecessor_end, duration)
                end = _add_working_hours(candidate, duration)
                predecessor_end = end
            calendars[machine].append((candidate, end))
            last_family[machine] = family
            rows.append({"order_id": order["order_id"], "product_id": product["product_id"],
                         "operation_id": f"{order['order_id']}-{int(route['sequence']):02d}",
                         "part_name": product["product_name"], "product_family": family,
                         "quantity": quantity, "priority": int(order["priority"]),
                         "due_hour": due_hour,
                         "release_hour": release_hour,
                         "stage": route["production_stage"], "sequence": int(route["sequence"]),
                         "eligible_machines": route["eligible_machine_ids"].split("|"),
                         "machine": machine, "start_hour": candidate, "end_hour": end,
                         "processing_hours": run, "setup_hours": setup,
                         "setup_matrix_penalty": float(route["setup_hours"]),
                         "tooling_constraint": f"Dedicated tooling required for {route['production_stage']}",
                         "late": end > due_hour})
    # If a backward placement cannot meet its due date, repair it forward through
    # the route while retaining finite machine capacity and precedence.
    for order_id in {row["order_id"] for row in rows}:
        operations = sorted((row for row in rows if row["order_id"] == order_id), key=lambda row: row["sequence"])
        predecessor_end = float(operations[0]["release_hour"]) if operations else 0.0
        for operation in operations:
            if operation["start_hour"] < predecessor_end:
                machine_calendar = calendars[operation["machine"]]
                old_interval = (operation["start_hour"], operation["end_hour"])
                if old_interval in machine_calendar:
                    machine_calendar.remove(old_interval)
                duration = float(operation["setup_hours"]) + float(operation["processing_hours"])
                operation["start_hour"] = _earliest_gap(machine_calendar, predecessor_end, duration)
                operation["end_hour"] = _add_working_hours(operation["start_hour"], duration)
                operation["late"] = operation["end_hour"] > operation["due_hour"]
                machine_calendar.append((operation["start_hour"], operation["end_hour"]))
            predecessor_end = operation["end_hour"]
    rows.sort(key=lambda row: (row["start_hour"], row["machine"], row["sequence"], row["order_id"]))
    return rows


def build_unscheduled_operations(data: dict[str, list[dict[str, str]]]) -> list[dict[str, Any]]:
    """Expand released/planned orders into operation-level unscheduled work."""
    products = {row["product_id"]: row for row in data["products"]}
    operations = []
    for order in data["production_orders"]:
        routes = sorted((row for row in data["routing"] if row["product_id"] == order["product_id"]),
                        key=lambda row: int(row["sequence"]))
        for route in routes:
            operations.append({"operation_id": f"{order['order_id']}-{int(route['sequence']):02d}",
                               "order_id": order["order_id"], "product_id": order["product_id"],
                               "part_name": products[order["product_id"]]["product_name"],
                               "product_family": order["product_family"], "quantity": int(order["quantity"]),
                               "priority": int(order["priority"]),
                               "due_hour": int(order["due_day"]) * HOURS_PER_WORKDAY - 8,
                               "release_hour": (int(order["release_day"]) - 1) * HOURS_PER_WORKDAY,
                               "stage": route["production_stage"], "sequence": int(route["sequence"]),
                               "eligible_machines": route["eligible_machine_ids"].split("|"),
                               "machine": _route_machine(route),
                               "processing_hours": int(order["quantity"]) * float(route["processing_hours_per_unit"]),
                               "setup_hours": 0.0,
                               "setup_matrix_penalty": float(route["setup_hours"]),
                               "tooling_constraint": f"Dedicated tooling required for {route['production_stage']}"})
    return sorted(operations, key=lambda row: (-row["priority"], row["due_hour"], row["order_id"], row["sequence"]))


def calculate_kpis(rows: list[dict[str, Any]], total_orders: int = 25) -> dict[str, Any]:
    """Calculate completed-order timeliness, changeover, resource load, and bottlenecks."""
    completion: dict[str, tuple[float, float]] = {}
    for row in rows:
        due = float(row["due_hour"])
        previous = completion.get(row["order_id"], (0.0, due))
        completion[row["order_id"]] = (max(previous[0], float(row["end_hour"])), due)
    fully_scheduled = {order_id: values for order_id, values in completion.items()
                       if sum(row["order_id"] == order_id for row in rows) >= 4}
    on_time = sum(end <= due for end, due in fully_scheduled.values())
    late = len(fully_scheduled) - on_time
    changeover = sum(float(row["setup_hours"]) for row in rows)
    load = sum(float(row["processing_hours"]) + float(row["setup_hours"]) for row in rows)
    capacity_per_machine = PLANNING_DAYS * WORKING_HOURS_PER_DAY
    utilization = {machine: 100.0 * sum(float(row["processing_hours"]) + float(row["setup_hours"])
                                        for row in rows if row["machine"] == machine) / capacity_per_machine
                   for machine in MACHINE_ROWS}
    bottlenecks = [machine for machine, value in utilization.items() if value >= 80.0]
    return {"on_time_delivery": 100.0 * on_time / len(fully_scheduled) if fully_scheduled else 0.0,
            "on_time_orders": on_time, "late_orders": late,
            "fully_scheduled_orders": len(fully_scheduled),
            "unscheduled_orders": max(0, total_orders - len(fully_scheduled)),
            "changeover_hours": changeover,
            "machine_utilization": 100.0 * load / (len(MACHINE_ROWS) * capacity_per_machine) if capacity_per_machine else 0.0,
            "utilization_by_machine": utilization, "bottlenecks": bottlenecks}


class APSDesktopApp:
    """Native Tkinter interface for the factory planning demonstration."""

    def __init__(self, root: tk.Tk, data: dict[str, list[dict[str, str]]]):
        """Initialize application data, widgets, events, and initial backlog."""
        self.root = root
        self.data = data
        self.rows: list[dict[str, Any]] = []
        self.unscheduled = build_unscheduled_operations(data)
        self.selected_operation: dict[str, Any] | None = None
        self.selected_backlog_operation: dict[str, Any] | None = None
        self.drag_source: str | None = None
        self.drag_origin: tuple[float, float] | None = None
        self.pixels_per_hour = 12
        self.left_margin = 130
        self.row_height = 78
        self.timeline_width = int(TIMELINE_HOURS * self.pixels_per_hour)
        self.rule = tk.StringVar(value=SCHEDULE_RULES[0])
        self.status = tk.StringVar(value="Synthetic factory data · native APS demo · no disruption planning")
        self._build_widgets()
        self._refresh_views()

    def _build_widgets(self) -> None:
        """Create the KPI bar, backlog, Gantt canvas, and property inspector."""
        self.root.title("Factory APS — Native Demonstration")
        self.root.geometry("1460x900")
        self.root.minsize(1100, 700)
        header = ttk.Frame(self.root, padding=(10, 8))
        header.pack(fill="x")
        self.kpi_vars = {key: tk.StringVar(value="—") for key in ("otd", "setup", "util", "on_time", "late", "bottlenecks")}
        kpi_cards = (("otd", "On-Time Delivery"), ("on_time", "On-time orders"),
                     ("late", "Late orders"), ("setup", "Changeover (hrs)"),
                     ("util", "Avg. machine utilization"), ("bottlenecks", "Bottlenecks"))
        for column, (key, label) in enumerate(kpi_cards):
            card = ttk.LabelFrame(header, text=label, padding=8)
            card.grid(row=0, column=column, padx=5, sticky="ew")
            ttk.Label(card, textvariable=self.kpi_vars[key], font=("Segoe UI", 16, "bold")).pack()
            header.columnconfigure(column, weight=1)
        controls = ttk.Frame(header)
        controls.grid(row=0, column=3, padx=10, sticky="e")
        ttk.Label(controls, text="Auto-scheduling rule").pack(anchor="w")
        ttk.Combobox(controls, textvariable=self.rule, values=SCHEDULE_RULES, state="readonly", width=28).pack(anchor="w")
        ttk.Button(controls, text="Auto-schedule", command=self._auto_schedule).pack(anchor="w", pady=(6, 0))

        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=4)
        left = ttk.Frame(body, padding=4, width=260)
        center = ttk.Frame(body, padding=4)
        right = ttk.Frame(body, padding=6, width=250)
        body.add(left, weight=1); body.add(center, weight=5); body.add(right, weight=1)
        self._build_left_sections(left)
        self._build_center_sections(center)
        self._build_inspector(right)
        ttk.Label(self.root, textvariable=self.status, anchor="w", padding=(8, 4)).pack(fill="x")
        self.root.bind_all("<ButtonRelease-1>", self._on_global_release)
        self.root.bind_all("<B1-Motion>", self._on_global_drag)

    def _build_left_sections(self, parent: ttk.Frame) -> None:
        """Create problem summary and operation-level unscheduled queue tabs."""
        self.left_tabs = ttk.Notebook(parent)
        self.left_tabs.pack(fill="both", expand=True)
        problems_tab = ttk.Frame(self.left_tabs, padding=6)
        unscheduled_tab = ttk.Frame(self.left_tabs, padding=6)
        self.left_tabs.add(problems_tab, text="Problems")
        self.left_tabs.add(unscheduled_tab, text="Unscheduled Operations")
        self.problems = tk.Listbox(problems_tab, height=16, activestyle="none")
        self.problems.pack(fill="both", expand=True)
        ttk.Label(unscheduled_tab, text="Drag an operation onto its resource and time.", wraplength=230).pack(anchor="w", pady=(0, 6))
        columns = ("operation", "part", "machine", "qty", "priority", "due")
        self.unscheduled_tree = ttk.Treeview(unscheduled_tab, columns=columns, show="headings", height=24, selectmode="browse")
        widths = (100, 100, 80, 45, 50, 45)
        labels = ("Operation", "Part", "Eligible resource", "Qty", "Priority", "Due")
        for column, label, width in zip(columns, labels, widths):
            self.unscheduled_tree.heading(column, text=label)
            self.unscheduled_tree.column(column, width=width, anchor="w" if column in ("operation", "part", "machine") else "center")
        self.unscheduled_tree.pack(fill="both", expand=True)
        self.unscheduled_tree.bind("<ButtonPress-1>", self._on_unscheduled_press)

    def _build_center_sections(self, parent: ttk.Frame) -> None:
        """Create Gantt, plots, resource utilization, and statistics workspaces."""
        self.center_tabs = ttk.Notebook(parent)
        self.center_tabs.pack(fill="both", expand=True)
        gantt_tab = ttk.Frame(self.center_tabs, padding=4)
        plots_tab = ttk.Frame(self.center_tabs, padding=8)
        resources_tab = ttk.Frame(self.center_tabs, padding=8)
        stats_tab = ttk.Frame(self.center_tabs, padding=8)
        self.center_tabs.add(gantt_tab, text="Gantt")
        self.center_tabs.add(plots_tab, text="Plots")
        self.center_tabs.add(resources_tab, text="Resources & Utilization")
        self.center_tabs.add(stats_tab, text="Schedule Statistics")
        self._build_timeline(gantt_tab)
        self._build_plots(plots_tab)
        self._build_resources(resources_tab)
        self._build_statistics(stats_tab)

    def _build_timeline(self, parent: ttk.Frame) -> None:
        """Create a horizontally scrollable finite Gantt canvas and time scale."""
        ttk.Label(parent, text="Finite Gantt Timeline · 5 working days", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        container = ttk.Frame(parent); container.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(container, background="white", highlightthickness=1, highlightbackground="#aaaaaa")
        horizontal = ttk.Scrollbar(container, orient="horizontal", command=self.canvas.xview)
        vertical = ttk.Scrollbar(container, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        self.canvas.grid(row=0, column=0, sticky="nsew"); vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        container.rowconfigure(0, weight=1); container.columnconfigure(0, weight=1)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)

    def _build_inspector(self, parent: ttk.Frame) -> None:
        """Build the operation properties profile for part, setup, and route links."""
        ttk.Label(parent, text="Operation Properties Profile", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 8))
        self.inspector = tk.Text(parent, width=30, height=28, wrap="word", state="disabled")
        self.inspector.pack(fill="both", expand=True)
        self._set_inspector("Select a scheduled operation to view its properties.")

    def _build_plots(self, parent: ttk.Frame) -> None:
        """Create native canvas plots for delivery status and resource utilization."""
        ttk.Label(parent, text="Schedule KPI Plots", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.plots_canvas = tk.Canvas(parent, background="white", height=470, highlightthickness=1, highlightbackground="#aaaaaa")
        self.plots_canvas.pack(fill="both", expand=True, pady=6)

    def _build_resources(self, parent: ttk.Frame) -> None:
        """Create the resource table with operation load and utilization status."""
        ttk.Label(parent, text="Resources and Utilization", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        columns = ("resource", "stage", "operations", "load", "utilization", "status")
        self.resource_tree = ttk.Treeview(parent, columns=columns, show="headings", height=16)
        for column, label, width in zip(columns, ("Resource", "Stage", "Ops", "Load (h)", "Utilization", "Status"), (100, 150, 50, 75, 85, 100)):
            self.resource_tree.heading(column, text=label)
            self.resource_tree.column(column, width=width, anchor="w" if column in ("resource", "stage", "status") else "center")
        self.resource_tree.pack(fill="both", expand=True, pady=8)

    def _build_statistics(self, parent: ttk.Frame) -> None:
        """Create the schedule statistics panel for orders, operations, and workload."""
        ttk.Label(parent, text="Schedule Statistics", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.statistics = tk.Text(parent, height=24, wrap="word", state="disabled")
        self.statistics.pack(fill="both", expand=True, pady=8)

    def _refresh_unscheduled(self) -> None:
        """Refresh the operation-level unscheduled queue after each plan edit."""
        for item in self.unscheduled_tree.get_children():
            self.unscheduled_tree.delete(item)
        self._unscheduled_by_id = {}
        for operation in self.unscheduled:
            operation_id = operation["operation_id"]
            self._unscheduled_by_id[operation_id] = operation
            resources = ", ".join(MACHINE_ROWS.get(machine, machine) for machine in operation["eligible_machines"])
            due_day = int(operation["due_hour"] // HOURS_PER_WORKDAY) + 1
            self.unscheduled_tree.insert("", "end", iid=operation_id, values=(
                operation_id, operation["part_name"], resources, operation["quantity"],
                operation["priority"], f"D{due_day}"))

    def _refresh_problems(self) -> None:
        """Summarize unscheduled, late, and overloaded-resource problems."""
        metrics = calculate_kpis(self.rows, len(self.data["production_orders"]))
        self.problems.delete(0, "end")
        self.problems.insert("end", f"Unscheduled operations: {len(self.unscheduled)}")
        self.problems.insert("end", f"Late orders: {metrics['late_orders']}")
        self.problems.insert("end", f"Orders fully scheduled: {metrics['fully_scheduled_orders']}")
        if metrics["bottlenecks"]:
            self.problems.insert("end", "Bottleneck resources (≥80%):")
            for machine in metrics["bottlenecks"]:
                self.problems.insert("end", f"  {MACHINE_ROWS[machine]} · {metrics['utilization_by_machine'][machine]:.1f}%")
        else:
            top = max(metrics["utilization_by_machine"], key=metrics["utilization_by_machine"].get)
            self.problems.insert("end", f"Highest-loaded resource: {MACHINE_ROWS[top]} · {metrics['utilization_by_machine'][top]:.1f}%")
        blocked = sum(1 for operation in self.unscheduled if operation["sequence"] > 1 and
                      not any(row["order_id"] == operation["order_id"] and row["sequence"] == operation["sequence"] - 1 for row in self.rows))
        if blocked:
            self.problems.insert("end", f"Waiting for predecessor operation: {blocked}")

    def _refresh_views(self) -> None:
        """Refresh all linked queue, problem, Gantt, plot, resource, and KPI views."""
        self._refresh_unscheduled()
        self._draw_gantt()
        self._update_kpis()
        self._refresh_problems()
        self._update_plots()
        self._update_resources()
        self._update_statistics()

    def _auto_schedule(self) -> None:
        """Schedule all outstanding operations with the selected dispatch rule."""
        self.rows = build_schedule(self.data, self.rule.get())
        self.unscheduled = []
        self.selected_operation = None
        self._refresh_views()
        self.status.set(f"Auto-scheduled {len(self.rows)} operations with {self.rule.get()}. Synthetic data; demo heuristic only.")

    def _draw_gantt(self) -> None:
        """Draw machine rows, hourly ticks, non-working breaks, jobs, and setup wedges."""
        canvas = self.canvas
        canvas.delete("all")
        height = 55 + len(MACHINE_ROWS) * self.row_height
        width = self.left_margin + self.timeline_width + 30
        canvas.configure(scrollregion=(0, 0, width, height))
        canvas.create_rectangle(0, 0, width, 45, fill="#f5f6f8", outline="")
        for day in range(PLANNING_DAYS):
            break_start = self.left_margin + (day * 24 + 16) * self.pixels_per_hour
            break_end = self.left_margin + (day * 24 + 24) * self.pixels_per_hour
            canvas.create_rectangle(break_start, 0, break_end, height, fill="#e7e9ec", outline="")
            canvas.create_text(break_start + 4, 35, text="Non-working break", anchor="w", fill="#6d7278", font=("Segoe UI", 8))
        for hour in range(TIMELINE_HOURS + 1):
            x = self.left_margin + hour * self.pixels_per_hour
            canvas.create_line(x, 20, x, height, fill="#e2e5e8")
            if hour % 4 == 0:
                canvas.create_text(x + 2, 12, text=f"{hour}:00", anchor="w", font=("Segoe UI", 8))
        for index, (machine, label) in enumerate(MACHINE_ROWS.items()):
            y0 = 48 + index * self.row_height
            canvas.create_rectangle(0, y0, width, y0 + self.row_height, fill="#fbfbfc", outline="#cbd0d5")
            canvas.create_text(8, y0 + 10, text=label, anchor="nw", width=self.left_margin - 14, font=("Segoe UI", 9, "bold"))
        for operation in self.rows:
            self._draw_operation(operation)
        if not self.rows:
            canvas.create_text(self.left_margin + 20, 65, text="Drag an unscheduled operation here, or use Auto-schedule.", anchor="nw", fill="#555")

    def _draw_operation(self, operation: dict[str, Any]) -> None:
        """Draw one schedule block with a dark striped setup wedge and due status."""
        if operation["machine"] not in MACHINE_ROWS:
            return
        machine_index = list(MACHINE_ROWS).index(operation["machine"])
        y0 = 48 + machine_index * self.row_height + 13
        x0 = self.left_margin + float(operation["start_hour"]) * self.pixels_per_hour
        x1 = self.left_margin + float(operation["end_hour"]) * self.pixels_per_hour
        y1 = y0 + 45
        color = FAMILY_COLORS.get(operation["product_family"], "#999999")
        outline = "#c9272c" if operation["late"] else "#2f3438"
        width = 3 if operation["late"] else 1
        self.canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline=outline, width=width, tags=("operation",))
        setup_width = min(max(float(operation["setup_hours"]) * self.pixels_per_hour, 0), max(0, x1 - x0))
        if setup_width:
            self.canvas.create_polygon(x0, y0, x0 + setup_width, y0, x0, y1,
                                       fill="#343a40", outline="#202428", tags=("operation",))
            for offset in range(3, int(setup_width), 6):
                self.canvas.create_line(x0 + offset, y1 - 2, min(x0 + offset + 18, x0 + setup_width), y0 + 2,
                                        fill="#92989e", width=1, tags=("operation",))
        label = f"{operation['order_id']} · {operation['stage']}"
        if operation["late"]:
            label += "  LATE"
        self.canvas.create_text(x0 + 4, y0 + 8, text=label, anchor="nw", fill="#111", font=("Segoe UI", 8, "bold"), tags=("operation",))
        operation["canvas_bounds"] = (x0, y0, x1, y1)

    def _update_kpis(self) -> None:
        """Recalculate delivery, late-order, setup, utilization, and bottleneck cards."""
        metrics = calculate_kpis(self.rows, len(self.data["production_orders"]))
        self.kpi_vars["otd"].set(f"{metrics['on_time_delivery']:.1f}%")
        self.kpi_vars["setup"].set(f"{metrics['changeover_hours']:.1f}")
        self.kpi_vars["util"].set(f"{metrics['machine_utilization']:.1f}%")
        self.kpi_vars["on_time"].set(str(metrics["on_time_orders"]))
        self.kpi_vars["late"].set(str(metrics["late_orders"]))
        self.kpi_vars["bottlenecks"].set(str(len(metrics["bottlenecks"])))

    def _update_plots(self) -> None:
        """Draw order timeliness and resource utilization plots on the plot page."""
        canvas = self.plots_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 620)
        metrics = calculate_kpis(self.rows, len(self.data["production_orders"]))
        canvas.create_text(24, 22, text="Order delivery status", anchor="nw", font=("Segoe UI", 11, "bold"))
        scheduled = max(1, metrics["fully_scheduled_orders"])
        plot_width = min(360, width // 2 - 60)
        ontime_width = plot_width * metrics["on_time_orders"] / scheduled
        late_width = plot_width * metrics["late_orders"] / scheduled
        canvas.create_rectangle(24, 58, 24 + ontime_width, 94, fill="#59a66e", outline="")
        canvas.create_rectangle(24 + ontime_width, 58, 24 + ontime_width + late_width, 94, fill="#cf5656", outline="")
        canvas.create_text(24, 108, text=f"On time: {metrics['on_time_orders']}   Late: {metrics['late_orders']}   Not fully scheduled: {metrics['unscheduled_orders']}", anchor="nw")
        start_x = width // 2 + 24
        canvas.create_text(start_x, 22, text="Resource utilization", anchor="nw", font=("Segoe UI", 11, "bold"))
        for index, (machine, label) in enumerate(MACHINE_ROWS.items()):
            y = 60 + index * 52
            value = metrics["utilization_by_machine"][machine]
            bar_width = min(250, max(0, value / 100 * 250))
            canvas.create_text(start_x, y, text=label, anchor="nw", width=130)
            bar_x = start_x + 140
            canvas.create_rectangle(bar_x, y + 2, bar_x + 250, y + 22, fill="#edf0f2", outline="")
            canvas.create_rectangle(bar_x, y + 2, bar_x + bar_width, y + 22,
                                    fill="#c94b4b" if value >= 80 else "#5594bb", outline="")
            canvas.create_text(bar_x + 255, y + 2, text=f"{value:.1f}%", anchor="nw")

    def _update_resources(self) -> None:
        """Refresh resource capacity, scheduled load, utilization, and bottleneck labels."""
        metrics = calculate_kpis(self.rows, len(self.data["production_orders"]))
        for item in self.resource_tree.get_children():
            self.resource_tree.delete(item)
        stage_by_machine = {row["machine_id"]: row["production_stage"] for row in self.data["machines"]}
        for machine, label in MACHINE_ROWS.items():
            operations = [row for row in self.rows if row["machine"] == machine]
            load = sum(float(row["processing_hours"]) + float(row["setup_hours"]) for row in operations)
            utilization = metrics["utilization_by_machine"][machine]
            status = "Bottleneck" if machine in metrics["bottlenecks"] else ("Idle" if not operations else "Available")
            self.resource_tree.insert("", "end", values=(label, stage_by_machine.get(machine, ""), len(operations),
                                                            f"{load:.1f}", f"{utilization:.1f}%", status))

    def _update_statistics(self) -> None:
        """Refresh operation, order, lateness, and pending-work summary statistics."""
        metrics = calculate_kpis(self.rows, len(self.data["production_orders"]))
        values = [f"Total orders: {len(self.data['production_orders'])}",
                  f"Scheduled operations: {len(self.rows)}",
                  f"Unscheduled operations: {len(self.unscheduled)}",
                  f"Fully scheduled orders: {metrics['fully_scheduled_orders']}",
                  f"On-time orders: {metrics['on_time_orders']}",
                  f"Late orders: {metrics['late_orders']}",
                  f"Average resource utilization: {metrics['machine_utilization']:.1f}%",
                  f"Total changeover time: {metrics['changeover_hours']:.1f} h",
                  "Bottleneck threshold: 80% of modeled five-day capacity",
                  f"Bottleneck resources: {', '.join(MACHINE_ROWS[m] for m in metrics['bottlenecks']) or 'None'}"]
        self.statistics.configure(state="normal")
        self.statistics.delete("1.0", "end")
        self.statistics.insert("1.0", "\n".join(values))
        self.statistics.configure(state="disabled")

    def _set_inspector(self, content: str) -> None:
        """Replace inspector text while keeping the widget read-only for users."""
        self.inspector.configure(state="normal")
        self.inspector.delete("1.0", "end")
        self.inspector.insert("1.0", content)
        self.inspector.configure(state="disabled")

    def _show_operation(self, operation: dict[str, Any]) -> None:
        """Show an operation's product, setup matrix, tooling, and route neighbors."""
        ordered = sorted((row for row in self.rows if row["order_id"] == operation["order_id"]), key=lambda row: row["sequence"])
        position = next(i for i, row in enumerate(ordered) if row is operation)
        predecessor = ordered[position - 1]["stage"] if position else "None"
        successor = ordered[position + 1]["stage"] if position + 1 < len(ordered) else "None"
        content = (f"Order: {operation['order_id']}\nPart: {operation['part_name']}\nBatch size: {operation['quantity']}\n"
                   f"Operation: {operation['stage']}\nMachine: {operation['machine']}\n"
                   f"Start / finish: {operation['start_hour']:.1f} / {operation['end_hour']:.1f} h\n"
                   f"Setup/changeover: {operation['setup_hours']:.2f} h\n"
                   f"Setup matrix penalty: {operation['setup_matrix_penalty']:.2f} h on family change\n"
                   f"Tooling constraint: {operation['tooling_constraint']}\n"
                   f"Predecessor: {predecessor}\nSuccessor: {successor}\nDue date: day {operation['due_hour'] / 24 + 1 / 3:.0f}\n"
                   f"Status: {'Late' if operation['late'] else 'On time'}")
        self._set_inspector(content)

    def _on_unscheduled_press(self, event: tk.Event) -> None:
        """Begin dragging the selected unscheduled operation toward the Gantt."""
        item_id = self.unscheduled_tree.identify_row(event.y)
        self.selected_backlog_operation = self._unscheduled_by_id.get(item_id)
        self.selected_operation = None
        self.drag_source = "unscheduled" if self.selected_backlog_operation else None
        self.drag_origin = (event.x_root, event.y_root)
        if self.selected_backlog_operation:
            self._show_pending_operation(self.selected_backlog_operation)

    def _on_canvas_press(self, event: tk.Event) -> None:
        """Select a scheduled block and prepare it for manual drag movement."""
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        self.drag_source = "scheduled"
        self.drag_origin = (event.x_root, event.y_root)
        self.selected_backlog_operation = None
        self.selected_operation = next((row for row in reversed(self.rows)
                                        if (bounds := row.get("canvas_bounds")) and bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]), None)
        if self.selected_operation:
            self._show_operation(self.selected_operation)

    def _canvas_drop_point(self) -> tuple[bool, float, float]:
        """Return whether the pointer is inside the canvas and its scrolled coordinates."""
        pointer_x, pointer_y = self.root.winfo_pointerxy()
        left, top = self.canvas.winfo_rootx(), self.canvas.winfo_rooty()
        local_x, local_y = pointer_x - left, pointer_y - top
        inside = 0 <= local_x <= self.canvas.winfo_width() and 0 <= local_y <= self.canvas.winfo_height()
        return inside, self.canvas.canvasx(local_x), self.canvas.canvasy(local_y)

    def _on_global_drag(self, event: tk.Event) -> None:
        """Show a guide line while an unscheduled or scheduled operation is dragged."""
        if not self.drag_source:
            return
        inside, x, _ = self._canvas_drop_point()
        self.canvas.delete("drag_cursor")
        if inside:
            self.canvas.create_line(x, 0, x, 48 + len(MACHINE_ROWS) * self.row_height,
                                    fill="#30363b", dash=(4, 3), tags=("drag_cursor",))

    def _on_global_release(self, event: tk.Event) -> None:
        """Drop a pending operation onto the Gantt or move an existing operation."""
        if not self.drag_source:
            return
        source = self.drag_source
        origin = self.drag_origin
        self.canvas.delete("drag_cursor")
        inside, x, y = self._canvas_drop_point()
        pointer_x, pointer_y = self.root.winfo_pointerxy()
        moved = bool(origin and (abs(pointer_x - origin[0]) >= 4 or abs(pointer_y - origin[1]) >= 4))
        if inside and moved:
            row_index = int((y - 48) // self.row_height)
            machines = list(MACHINE_ROWS)
            if 0 <= row_index < len(machines):
                machine = machines[row_index]
                requested_hour = max(0, round((x - self.left_margin) / self.pixels_per_hour))
                if source == "unscheduled" and self.selected_backlog_operation:
                    self._schedule_manual_operation(self.selected_backlog_operation, machine, requested_hour)
                elif source == "scheduled" and self.selected_operation:
                    self._move_scheduled_operation(self.selected_operation, machine, requested_hour)
        self.drag_source = None
        self.drag_origin = None

    def _schedule_manual_operation(self, operation: dict[str, Any], machine: str, requested_hour: float) -> None:
        """Schedule one dragged operation while enforcing eligibility and precedence."""
        if machine not in operation["eligible_machines"]:
            self.status.set("Drop rejected: the selected resource is not eligible for this operation.")
            return
        predecessor = next((row for row in self.rows if row["order_id"] == operation["order_id"]
                            and row["sequence"] == operation["sequence"] - 1), None)
        if operation["sequence"] > 1 and predecessor is None:
            self.status.set("Schedule the predecessor operation first.")
            self.left_tabs.select(0)
            return
        ready = max(float(operation["release_hour"]), float(predecessor["end_hour"]) if predecessor else 0.0,
                    float(requested_hour))
        intervals = [(row["start_hour"], row["end_hour"]) for row in self.rows if row["machine"] == machine]
        start = _earliest_gap(intervals, ready, float(operation["setup_matrix_penalty"]) + float(operation["processing_hours"]))
        prior_family = next((row["product_family"] for row in sorted(
            (row for row in self.rows if row["machine"] == machine and row["end_hour"] <= start),
            key=lambda row: row["end_hour"], reverse=True)), None)
        operation["setup_hours"] = operation["setup_matrix_penalty"] if prior_family != operation["product_family"] else 0.0
        duration = float(operation["setup_hours"]) + float(operation["processing_hours"])
        # Recompute because the estimated gap above included the worst-case setup.
        start = _earliest_gap(intervals, ready, duration)
        scheduled = dict(operation, machine=machine, start_hour=start,
                         end_hour=_add_working_hours(start, duration),
                         late=_add_working_hours(start, duration) > operation["due_hour"])
        self.rows.append(scheduled)
        self.unscheduled = [row for row in self.unscheduled if row["operation_id"] != operation["operation_id"]]
        self.selected_operation = scheduled
        self._refresh_views()
        self._show_operation(scheduled)
        self.status.set(f"Manually scheduled {operation['operation_id']} on {MACHINE_ROWS[machine]} at hour {start:.0f}.")

    def _move_scheduled_operation(self, operation: dict[str, Any], machine: str, requested_hour: float) -> None:
        """Move an existing operation and shift downstream stages when required."""
        if machine not in operation["eligible_machines"]:
            self.status.set("Move rejected: the selected resource is not eligible for this operation.")
            return
        same_order = sorted((row for row in self.rows if row["order_id"] == operation["order_id"]), key=lambda row: row["sequence"])
        others = [row for row in self.rows if row is not operation and row["machine"] == machine]
        intervals = [(row["start_hour"], row["end_hour"]) for row in others]
        predecessor = next((row for row in same_order if row["sequence"] == operation["sequence"] - 1), None)
        ready = max(requested_hour, float(predecessor["end_hour"]) if predecessor else float(operation["release_hour"]))
        duration = float(operation["setup_hours"]) + float(operation["processing_hours"])
        new_start = _earliest_gap(intervals, ready, duration)
        operation["machine"] = machine
        operation["start_hour"] = new_start
        operation["end_hour"] = _add_working_hours(new_start, duration)
        operation["late"] = operation["end_hour"] > operation["due_hour"]
        previous_end = operation["end_hour"]
        for successor in (row for row in same_order if row["sequence"] > operation["sequence"]):
            if successor["start_hour"] < previous_end:
                successor_intervals = [(row["start_hour"], row["end_hour"]) for row in self.rows if row is not successor and row["machine"] == successor["machine"]]
                successor_duration = float(successor["setup_hours"]) + float(successor["processing_hours"])
                successor["start_hour"] = _earliest_gap(successor_intervals, previous_end, successor_duration)
                successor["end_hour"] = _add_working_hours(successor["start_hour"], successor_duration)
                successor["late"] = successor["end_hour"] > successor["due_hour"]
            previous_end = successor["end_hour"]
        self._refresh_views()
        self._show_operation(operation)
        self.status.set(f"Moved {operation['operation_id']} to hour {new_start:.0f}; resource collisions avoided.")

    def _show_pending_operation(self, operation: dict[str, Any]) -> None:
        """Show requirements for a selected operation that is not yet scheduled."""
        predecessor = "None" if operation["sequence"] == 1 else f"{operation['order_id']}-{operation['sequence'] - 1:02d}"
        successor = f"{operation['order_id']}-{operation['sequence'] + 1:02d}" if operation["sequence"] < 4 else "None"
        content = (f"Unscheduled operation: {operation['operation_id']}\nOrder: {operation['order_id']}\n"
                   f"Part: {operation['part_name']}\nBatch size: {operation['quantity']}\n"
                   f"Operation: {operation['stage']}\nEligible resources: {', '.join(operation['eligible_machines'])}\n"
                   f"Processing time: {operation['processing_hours']:.2f} h\n"
                   f"Setup matrix penalty: {operation['setup_matrix_penalty']:.2f} h\n"
                   f"Tooling constraint: {operation['tooling_constraint']}\n"
                   f"Predecessor: {predecessor}\nSuccessor: {successor}")
        self._set_inspector(content)


def run_app(dataset_folder: Path) -> None:
    """Start the native Tkinter application with the selected factory dataset."""
    root = tk.Tk()
    APSDesktopApp(root, load_data(dataset_folder))
    root.mainloop()


def main() -> None:
    """Run the native APS interface or print a command-line schedule smoke summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).parent / "dataset")
    parser.add_argument("--smoke", action="store_true", help="build a schedule and print its operation count")
    parser.add_argument("--rule", choices=SCHEDULE_RULES, default=SCHEDULE_RULES[0])
    args = parser.parse_args()
    if args.smoke:
        operations = build_schedule(load_data(args.dataset), args.rule)
        print(f"Generated {len(operations)} illustrative operations using {args.rule}")
    else:
        run_app(args.dataset)


if __name__ == "__main__":
    main()
