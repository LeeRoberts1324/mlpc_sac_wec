# Data Dictionary

## General Conventions

All tabular records in `results/` are encoded as UTF-8 CSV files with header rows, where empty cells denote unavailable or inapplicable entries. Configuration files and scalar summary records use JSON. Across all files, `Wave 1` through `Wave 6` serve as consistent anonymous pairing keys for the six independent test wave realizations, and `G1-S1` through `G5-S3` denote anonymous training positions across the five three seed groups without exposing internal random seeds.

- **Sea state and tide coordinates**: `tide_m` and `dh_m` denote signed tidal offsets in meters, `tide_set` lists the offsets evaluated in a stress suite, `Hs_m` is significant wave height in meters, and `Tp_s` is peak wave period in seconds.
- **Power and energy flow**: `net_W` reports mean net charging power, while `in_W` and `out_W` report positive battery charging inflow and battery backflow magnitudes in watts. The battery backflow ratio `eta_out_pct` equals 100 times total outflow divided by total inflow, and multi policy group summaries average the individual policy ratios. `Pabs` denotes mechanical power absorbed by the power take off.
- **Safety and event counters**: `screen` and `safety_layer_on` indicate whether predictive safety screening is active. `override_pct` and `rewrite_pct` report the percentage of inner steps where the command is modified. `slips` counts magnetic pole slip crossings, `fb` counts empty feasible set fallback steps, `hard` records hard limit violations, and `min_g_sync_J` reports the minimum synchronization margin in joules. Incomplete stress runs contribute their observed event counts and completed duration; interpret mean metrics together with `n_complete`.
- **Statistical columns**: `sd` denotes sample standard deviation, `p_paired_t` and `p_wilcoxon_exact` are unadjusted two sided probabilities, and `p_Holm` applies step down Holm Bonferroni adjustment across the seven primary deployed comparisons only. `diff_wave_*_W` stores reference minus baseline power within each wave record, and `ci95` columns report two sided 95% Student confidence bounds.

## Evaluation Files in `results/`

| File | Observation Unit and Role |
| :--- | :--- |
| `nominal_case_metrics.csv` | 300 nominal case records covering ten policies across identical wave and tide keys; source table for nominal Table 4 statistics. |
| `table4_per_tide.csv` | Per tide, unseen pair, and five tide aggregate statistics for the six principal controllers (dynamic rows of Table 4 come from `mooring_transfer.csv`). |
| `paired_wave_statistics.csv` | Fifteen paired six wave comparisons covering deployed MLPC-SAC, the median validation group, and the additional compliant DC-SAC comparator. |
| `table3_ablations.csv` | Eight published ablation settings matching the displayed precision of Table 3, where low tide corresponds to the `-0.40 m` offset. |
| `matched_seed_results.csv` | Fifteen matched training positions per reinforcement learning family, with flags marking within group validation winners. |
| `mlpc_seed_selection.csv` | Validation and holdout test metrics for the selected checkpoint at each of the fifteen MLPC-SAC training positions. |
| `validation_milestones.csv` | Sixty MLPC-SAC validation checkpoints, each aggregating nine validation runs; penalized selection scores are computed directly on load. |
| `supporting_case_metrics.csv` | Anonymized per case summaries for the safety ablation, dynamic mooring, off design stress, sensitivity, and cross period baseline suites. |
| `safety_ablation.csv` | Eight controllers evaluated with safety screening enabled and disabled; mechanical power absorption was not logged for optimal fixed damping. |
| `grid_case_metrics.csv` | Per run candidate grid records, where `select_p99_ms` is the within run 99th percentile screening latency including direct pass steps. |
| `safety_candidate_grid.csv` | Candidate grid summaries grouped by wave height, reporting run averaged 99th percentile latencies and same state shadow audit counts comparing discrete sets on identical triggered states. |
| `steep_wave_safety.csv` | Steep wave slip counts over full observed durations and, where paired runs terminate early, over common matched horizons (`matched_seconds`). |
| `off_design_safety.csv` | Off design wave sweeps, acceleration prediction error tests, and current loop lag or delay evaluations (the 4.50 s wave sweep and matched stress suite use distinct tide sets). |
| `sensitivity.csv` | Twenty seven parametric and sensing perturbations across 1,710 runs plus a 30 run basic sensing reference; encoder noise values are standard deviations and differ between standalone (`1.00 mm`) and combined harsh (`0.50 mm`) tests. |
| `mooring_transfer.csv` | Mean net power, line force metrics, and contact statistics across the seabed supported branch (30 nominal runs per controller) and the matched ten case dynamic mooring suite. |
| `mooring_hysteresis.json` | Signed vertical fairlead reaction forces in kilonewtons (positive downward pull, negative upward reaction) and cycle hysteresis work in joules. |
| `cross_period_rice.csv` | Paired fixed frequency and causal Rice frequency adaptation runs across four peak periods and six waves per period. |
| `cross_period_summary.csv` | Period averaged net power and backflow summaries for both frequency modes and reference baselines. |
| `passivity_case_metrics.csv` | Per case mechanical power absorption, sliding window statistics, and outer loop slew summaries across all 30 nominal runs. |
| `passivity_by_tide.csv` | Per tide averages of case statistics alongside the worst 4.50 s sliding window power at each tidal offset. |
| `passivity_summary.json` | Pooled 4.50 s sliding window counts, 20 ms amplitude and phase increment quantiles, and spectral energy fractions across all nominal runs. |
| `gru_probe_folds.csv` | Six fold leave one wave out probe scores for the frozen GRU hidden state and the latest single frame, where balanced accuracy averages slack recall and taut specificity. |
| `gru_probe_summary.json` | Pooled classification and continuous span regression metrics with fold dispersion, reporting `rmse_m` in meters. |
| `baseline_tuning.csv` | Search budgets, validation selection rules, and chosen settings across all benchmark controllers. |
| `backflow_threshold.csv` | Backflow penalty sweep for DC-SAC and current weight sweep for IMM-MPC alongside MLPC-SAC reference points. |
| `runtime_summary.json` | Archived training wall clock times, operation counts, model weight sizes, and desktop CPU single thread inference latencies. |

## Controller Observation and Plant Interface

The observation vector defined in `configs/observation.json` orders its 15 channels as relative displacement (m), relative and inner cylinder velocities (m/s), q axis and d axis stator currents (A), rotor angular speed (rad/s), previous normalized command, DC bus voltage (V), sine and cosine of magnetic load angle, normalized converter overload exposure and recovery timers, two motion coordinates, and envelope radius (m). Each raw channel is normalized via `(value - center) / scale`.

The illustrative plant file (`configs/example_illustrative_plant.json`) and schema (`configs/plant_schema.json`) use consistent SI units for custom device input via `--plant-config`:

| Parameter Group | Fields and SI Units |
| :--- | :--- |
| Hydrodynamics | Body masses `m_*` and added masses `A_*` in kg; radiation damping `D_*` in N s/m; hydrostatic stiffness `K_hs_*` in N/m (subscripts `o` and `i` denote outer float and inner cylinder). |
| Mooring | Line count `n_lines` (integer), per line axial stiffness `k_per_line` and unit submerged weight `weight_per_line` in N/m, and lengths `L0`, `D0` in m. |
| Drivetrain | Equivalent inertia `J_eq` in kg m², rotational damping `b_r` in N m s/rad, magnetic lead screw lead `mls_lead` in m/rev, peak magnetic thrust `F_pk` in N, translational reduced mass `m_red` in kg, stroke limits in m, dimensionless `gear_ratio`, and integer `pole_pairs`. |
| Electrical | Torque constant `k_t` in N m/A, resistances (`R_s`, `r_on`, `R_bat`) in ohms, inductance `L_s` in H, capacitance `C_dc` in F, voltages (`V_bat`, `bus_floor`) in V, current limits in A, current slew rate `iq_slew` in A/s, and dimensionless `voltage_margin`. The illustrative interface assumes equal d and q inductances and derives magnetic flux linkage from `k_t` and `pole_pairs`. |
