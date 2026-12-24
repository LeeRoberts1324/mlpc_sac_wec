# MLPC-SAC for Two Body Wave Energy Converters

This repository accompanies the article *Motion-Locked Reinforcement Learning Control for Two-Body Direct-Drive Wave Energy Converters under Slack–Taut Moorings* by Jiawei Li, Weimin Wu, Guodong Fan, and Huashun Li. It provides the dual rate motion locked phase control algorithm, the predictive safety layer, the recurrent soft actor critic training protocol, three frozen actor checkpoints, and anonymized evaluation tables from the study.

## Overview

The control architecture separates fast current synthesis from slow policy adaptation across changing tidal mooring conditions. At each 10 ms inner step, causal filters extract normalized heave motion coordinates and an envelope gate synthesizes stator current without rectangular clipping. Every 20 ms, a recurrent actor observes a 4.50 s history of sealed housing measurements and updates the current amplitude and phase angle inside a bounded 65 degree dissipative cone. A predictive safety layer screens each command over 0.5 ms substeps to protect the magnetic lead screw, stroke bounds, and converter voltage headroom.

To protect proprietary apparatus parameters, the repository decouples the control software from the research device simulator. Verification scripts that evaluate physical plant formulas run on generic illustrative values in `configs/example_illustrative_plant.json` by default, while all reported performance tables and statistical comparisons are reproduced directly from the anonymized evaluation records in `results/`.

## Quick Verification

Install the minimal CPU dependencies from the repository root and run the full verification suite:

```bash
python -m pip install -r requirements.txt
python scripts/verify_all.py
```

The suite runs seven standalone verification scripts and sixteen unit tests on CPU without requiring a simulator, a GPU, or external data downloads. Each script verifies its numerical assertions and exits with a nonzero status if any check fails.

| Verification Task | Command |
| :--- | :--- |
| Run the full control pathway from observation history to safety screening | `python scripts/demo_controller.py` |
| Recompute Table 4 summaries, six wave paired intervals, and Holm corrections | `python scripts/reproduce_statistics.py` |
| Verify checkpoint hashes, parameter counts, and deterministic inference | `python scripts/verify_checkpoints.py` |
| Check dissipative cone inversion, frozen band margin, and switching limits | `python scripts/verify_passivity_and_cone.py` |
| Evaluate analytical port impedance transitions on a supplied plant file | `python scripts/verify_port_impedance.py` |
| Test predictive safety decisions across 11, 41, and 101 candidate grids | `python scripts/verify_safety.py` |
| Validate initialization, reward scaling, validation selection, and baselines | `python scripts/verify_training_protocol.py` |

## Supplying Custom Plant Parameters

Scripts that evaluate physical plant formulas (`demo_controller.py`, `verify_safety.py`, and `verify_port_impedance.py`) accept a private JSON file in SI units via `--plant-config`:

```bash
python scripts/demo_controller.py --plant-config path/to/your_plant.json
```

Use `configs/plant_schema.json` and `configs/example_illustrative_plant.json` as templates when preparing custom hydrodynamic, mooring, and drivetrain inputs. The bundled example uses synthetic round numbers solely to exercise the software interfaces and does not represent the identified parameters of the authors' apparatus. When adapting the controller to a different converter or mechanical drivetrain, verify the actuator sign convention, port impedance transition, and voltage headroom limits under that system's physical ratings, as the frozen actor checkpoints remain coupled to the fixed observation scaling defined in `configs/observation.json`.

## Repository Contents

- `configs/`: Public controller parameters, observation channel order and affine scaling, training hyperparameters, baseline schedules, and the generic illustrative plant schema.
- `src/`: Modular implementations of the envelope gated inner loop, dissipative cone bijection, causal Rice frequency estimator, recurrent soft actor critic networks, training scheduler, predictive safety layer, reference baselines, and analytical mooring branches.
- `checkpoints/`: Three frozen actor weights (`mlpc_sac_deployed.pt`, `mlpc_sac_median.pt`, and `dc_sac_constrained.pt`) cleaned of internal training metadata, together with SHA-256 checksums.
- `results/`: Anonymized per case and aggregate evaluation tables covering Table 3, Table 4, multi seed reproducibility, safety stress tests, sensitivity sweeps, mooring transfer, cross period adaptation, and recurrent hidden state probing.
- `scripts/` and `tests/`: Executable verification scripts and unit tests.

## Scope and Availability

This release supports deterministic policy inference, analytical method checks, controller level demonstrations, and independent reproduction of all statistical comparisons reported in the manuscript. The full wave to wire simulator, three dimensional geometry, nonlinear hydrostatic tables, and coupled simulation project files are excluded from this public repository; please consult the Data Availability Statement of the article regarding access requests for proprietary geometry and project files.

Additional technical notes are organized in [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [DATA_DICTIONARY.md](DATA_DICTIONARY.md), and [checkpoints/README.md](checkpoints/README.md). Citation metadata is provided in [CITATION.cff](CITATION.cff), and the code is released under the [MIT License](LICENSE).
