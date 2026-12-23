Scripts for generating the paper's tables and figures from the benchmark results
(results/*.json). Run everything from the project root, e.g.
    python3 scripts/make_energy_occupancy_tables.py

Tables (LaTeX; energy/occupancy write to paper-dxbenchmarking/, the others to tables/)
* make_energy_occupancy_tables.py  Energy and Occupancy method-coverage tables (Batch DD / Online DD; no River)
* make_french_motor_tables.py      French Motor covariate (a/b), prior and cross-tool agreement tables
* make_elec2_tables.py             Elec2 concept-drift table

Figures
* generate_nonfunctional_figure.py            runtime / CPU time / memory per tool; argument: energy | french-motor | elec2


