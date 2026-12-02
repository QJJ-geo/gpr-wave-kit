# Assumption Ledger (`gpr-wave-kit`)

This ledger records deliberate architectural and physical conventions before code depends on them.

| ID | Topic | Declared Assumption | Rationale / Trigger to Revisit |
| :--- | :--- | :--- | :--- |
| A1 | Python & Packaging | `Python >= 3.11`, `src/` layout, `hatchling` build backend, managed with `uv`. | Keeps CI fast and modern; lower only if an upstream dependency requires Python 3.10. |
| A2 | Core Dependencies | Keep Rung F0 core runtime dependent only on `numpy>=1.26`. Add `scipy`, `matplotlib`, or `h5py` only when Rung F1/F2 introduces features requiring them (or as optional extras). | Minimizes install friction and avoids bloating downstream environments. |
| A3 | `BScan` Array Convention | 2D array `data` has shape `(nt, nx)` with axis 0 = fast time (seconds, `dt > 0`) and axis 1 = horizontal profile distance (meters, `dx > 0`), stored as finite `float64`. | Matches standard geophysical B-scan matrix convention (`time x trace`). |
| A4 | Synthetic Kinematics (Rung F0) | Analytical 2D generator models zero-offset two-way travel times in a homogeneous medium of wave velocity `v` (m/s): point scatterer at `(x0, z0)` gives `t(x) = 2 * sqrt((x - x0)^2 + z0^2) / v`; horizontal layer at depth `z` gives `t = 2 * z / v`. Optional geometric spreading is explicit and off by default (`spherical_spreading=False`) so amplitude unit tests remain exact. | Provides clean analytical ground truth for migration apex verification in Rung F3. Full wave-equation FDTD belongs in `gprMax` (integrated via Rung F2 I/O). |
| A5 | License & Data Boundary | MIT License; all bundled tests and examples use purely synthetic data generated in code or openly licensed public schemas. No proprietary field datasets may ever be committed. | Compatible with `SimPEG` / `PyLops` / open-science workflows and institutional data agreements. |
