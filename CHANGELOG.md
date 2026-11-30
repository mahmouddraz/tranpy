# Changelog

## 0.2.0

The package is organised by analysis problem: `grids`, `datasets`, `solvers`
(`dynamics`, `powerflow`), `stability.transient` (`scenarios`, `direct`, `learn`) and `core`.
The 0.1 module layout is not kept.

### Added
- ANDES simulation engine with islanding, fault clearing and frequency checks.
- Scenario protocols: baseline, stress test and normal operation, each with its label criterion.
- German transmission grid case and dynamic case building from grid tables.
- Power flow with pandapower and pypowsybl on the same grid tables.
- Direct methods: equal-area criterion, SIME, PEBS, energy function and CCT bisection.
- Early prediction on short windows after fault inception or clearing.
- Grouped evaluation splits by faulted line or loading band.
- Hyperparameter tuning for all registered models, MLflow tracking, class-imbalance handling.
- Extras: `andes`, `pandapower`, `powsybl`, `parquet`, `grid`.

### Changed
- Published datasets and pretrained models are downloaded from Hugging Face
  (`mdraz/gridfman`, tag `tranpy-data-v1`) instead of GitHub releases.
- Public names carry their units, for example `time_s`, `cct_s`, `delta_rad`, `max_line_loading_pu`.
- `CimTables` is now `tranpy.grids.tables.GridTables`; `ConventionalPrediction` is `DirectPrediction`.
- `generate_events` uses the label criterion of the chosen protocol and rejects unknown protocols,
  faults the engine cannot model and simulations shorter than the scenario needs.
- `AndesEngine` reports the frequency of its case; custom cases need no built-in system name.
- In pypowsybl, neighbour injections no longer take part in the distributed slack (as in pandapower).
- Logistic regression runs up to 1,000 iterations, so it converges on the bundled data.
- Docstrings are one line; internal notes, research material and deployment files left the repository.

### Removed
- The German grid builder is no longer installed; its source stays in `src/gridbuilder`.

## 0.1.4

Last release of the 0.1 line.
