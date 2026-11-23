# APS application changes

- Replaced the Streamlit APS web interface with a native Tkinter desktop application in `aps_demo.py`.
- Removed disruption scenario selection and all disruption-table loading from the APS application. It uses factory machines, products, orders, routings, BOM, materials, and inventory reference files only.
- Added dynamic on-time delivery, changeover-hours, and average machine-utilization KPIs.
- Added `Forward ASAP`, `Backward from Due Date`, and `Minimize Setups` dispatch rules.
- Added a four-resource finite Gantt, hourly axis, shaded daily non-working periods, setup wedges, late flags, backlog assignment, collision-aware drag movement, and a job property inspector.
- Replaced disruption-focused APS tests with tests for resource eligibility, collision avoidance, APS inputs, and KPI output.
- Updated `README.md` with native application launch steps and capability limits.
- Replaced the work-order backlog/assign button with a Problems view and operation-level Unscheduled Operations queue.
- Added drag-and-drop from the unscheduled queue to an eligible resource/time, while preserving the existing drag-to-move behavior for scheduled operations.
- Added Plots, Resources & Utilization, Schedule Statistics, and expanded Operation Properties Profile views. KPI cards now include on-time/late orders and bottlenecks.

All scheduling remains illustrative. The APS demo does not claim optimality and does not plan around disruptions.
