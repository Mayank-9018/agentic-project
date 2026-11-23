"""APS adapter interface and implementation wrapping synthetic_factory/aps_demo.py."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol
from src.aps.models import APSInput, APSResult, ScheduleKPIs, ScheduledOperation


class APSAdapterInterface(Protocol):
    """Interface protocol for scheduling engines."""

    def schedule(self, aps_input: APSInput) -> APSResult:
        """Generate a production schedule based on the input specifications."""
        ...

    def calculate_kpis(self, schedule: List[ScheduledOperation]) -> ScheduleKPIs:
        """Calculate KPI metrics for a given schedule."""
        ...


class DummyAPSAdapter:
    """Adapter bridging the existing dummy APS heuristic in synthetic_factory/aps_demo.py."""

    def __init__(self, dataset_path: Path):
        self.dataset_path = Path(dataset_path)
        # Ensure synthetic_factory can be imported if needed
        factory_dir = self.dataset_path.parent
        if str(factory_dir) not in sys.path:
            sys.path.insert(0, str(factory_dir))

        try:
            import aps_demo  # type: ignore
            self._aps_demo = aps_demo
        except ImportError as exc:
            raise ImportError(
                f"Could not import 'aps_demo' from {factory_dir}. Ensure synthetic_factory is intact."
            ) from exc

        self._data = self._aps_demo.load_data(self.dataset_path)

    def reload_data(self) -> None:
        """Reload datasets from disk."""
        self._data = self._aps_demo.load_data(self.dataset_path)

    def schedule(self, aps_input: APSInput) -> APSResult:
        """Execute the heuristic scheduler against the specified orders and rules."""
        order_ids_set = set(aps_input.affected_order_ids) if aps_input.affected_order_ids else None
        raw_rows = self._aps_demo.build_schedule(
            data=self._data,
            rule=aps_input.rule,
            order_ids=order_ids_set,
            machine_overrides=aps_input.machine_overrides,
        )

        scheduled_ops: List[ScheduledOperation] = [
            ScheduledOperation(
                order_id=r["order_id"],
                product_id=r["product_id"],
                operation_id=r["operation_id"],
                part_name=r["part_name"],
                product_family=r["product_family"],
                quantity=int(r["quantity"]),
                priority=int(r["priority"]),
                due_hour=float(r["due_hour"]),
                release_hour=float(r["release_hour"]),
                stage=r["stage"],
                sequence=int(r["sequence"]),
                eligible_machines=r["eligible_machines"],
                machine=r["machine"],
                start_hour=float(r["start_hour"]),
                end_hour=float(r["end_hour"]),
                processing_hours=float(r["processing_hours"]),
                setup_hours=float(r["setup_hours"]),
                setup_matrix_penalty=float(r["setup_matrix_penalty"]),
                tooling_constraint=r["tooling_constraint"],
                late=bool(r["late"]),
            )
            for r in raw_rows
        ]

        total_orders = len(aps_input.affected_order_ids) if aps_input.affected_order_ids else len(self._data["production_orders"])
        raw_kpis = self._aps_demo.calculate_kpis(raw_rows, total_orders=total_orders)
        load = sum(float(r.processing_hours) + float(r.setup_hours) for r in scheduled_ops)

        kpis = ScheduleKPIs(
            fully_scheduled_orders=raw_kpis.get("fully_scheduled_orders", len(raw_rows) // 4),
            on_time_orders=raw_kpis.get("on_time_orders", 0),
            late_orders=raw_kpis.get("late_orders", 0),
            changeover_hours=round(float(raw_kpis.get("changeover_hours", 0.0)), 2),
            total_load_hours=round(load, 2),
            average_utilization_pct=round(float(raw_kpis.get("machine_utilization", 0.0)), 2),
            bottlenecks=raw_kpis.get("bottlenecks", []),
            utilization_by_machine={
                m: round(float(pct), 2) for m, pct in raw_kpis.get("utilization_by_machine", {}).items()
            },
        )

        return APSResult(
            success=True,
            mode="dummy_aps_heuristic",
            operation_count=len(scheduled_ops),
            schedule=scheduled_ops,
            kpis=kpis,
            metadata={"rule": aps_input.rule, "total_orders_considered": total_orders},
        )

    def calculate_kpis(self, schedule: List[ScheduledOperation]) -> ScheduleKPIs:
        """Calculate KPI metrics for a list of scheduled operations."""
        raw_rows = [op.model_dump() for op in schedule]
        unique_orders = {op.order_id for op in schedule}
        raw_kpis = self._aps_demo.calculate_kpis(raw_rows, total_orders=len(unique_orders))
        load = sum(float(r.processing_hours) + float(r.setup_hours) for r in schedule)
        return ScheduleKPIs(
            fully_scheduled_orders=raw_kpis.get("fully_scheduled_orders", len(schedule) // 4),
            on_time_orders=raw_kpis.get("on_time_orders", 0),
            late_orders=raw_kpis.get("late_orders", 0),
            changeover_hours=round(float(raw_kpis.get("changeover_hours", 0.0)), 2),
            total_load_hours=round(load, 2),
            average_utilization_pct=round(float(raw_kpis.get("machine_utilization", 0.0)), 2),
            bottlenecks=raw_kpis.get("bottlenecks", []),
            utilization_by_machine={
                m: round(float(pct), 2) for m, pct in raw_kpis.get("utilization_by_machine", {}).items()
            },
        )
