# A surrogate-guided framework for shot-efficient measurement and error-bounded decisions in quantum classifiers

Anurag Kumar Thakur and Ravishankar Mehta

Department of Computer Science and Engineering, Birla Institute of Technology, Mesra, Ranchi, India

This repository holds the code, the printed outputs, the results, the tables and the figures of the paper. A quantum classifier gives its answer through repeated shots, and a classical surrogate of the circuit often knows that answer in advance. The study measures how many shots are needed to confirm it at a fixed error level. A sequential bet on the shots, with stakes set by the surrogate, certifies each answer, and exact recursions give the average number of shots for every input.

![Shots for one input](figures/fig2_one_input.png)

## Folders

| Folder | Content |
|---|---|
| `src/simulator` | circuit simulator, betting rule and exact recursion for the stopping time, with the inner loops in C |
| `src/training` | data, circuits and training, and a script that stores and restores the trained parameters |
| `src/analysis` | the experiments on simulated circuits |
| `src/reporting` | scripts that make the numbers, tables and figures of the paper |
| `ibm/noise_models` | the classifiers on noise models of three IBM processors |
| `ibm/recorded_shots` | the rule on recorded shots of seven IBM processors |
| `ibm/hardware` | a run on an IBM processor of your choice |
| `tests` | checks of the simulator, the recursion and every theorem |
| `outputs` | the printed output of every script |
| `results/tables` | Tables 1 to 9 |
| `results/raw` | the results behind the tables and figures |
| `results/ibm` | the simulated test run of `ibm/hardware` |
| `figures` | Figs. 1 to 9 as PDF and PNG files |

The output of a script has the name of the script. For example, `src/analysis/audit.py` printed `outputs/analysis/audit.txt`. `outputs/training` has one file for each group of circuits, and `run_all.sh` shows the command behind every file.

## From script to paper

| Script | Content | Paper |
|---|---|---|
| `tests/checks.py` | simulator, recursion and Theorems 1 to 7 | Sections 3 to 5 |
| `src/training/models.py` | preprocessing, circuits and training | Section 6 |
| `src/analysis/classical_models.py` | logistic regression and perceptron | Table 1 |
| `src/analysis/shot_curves.py` | shots against the probability of the outcome | Section 7.1, Figs. 2 and 3a |
| `src/analysis/one_qubit.py` | all rules and surrogates for one measured qubit | Sections 7.2 and 7.3, Tables 3 and 4, Figs. 3 and 4 |
| `src/analysis/predicted_shots.py` | shots predicted from drift and variance | Section 7.2, Fig. 3d |
| `src/analysis/levels_and_weights.py` | other error levels, hedge weight and run time | Sections 7.1 to 7.3, Fig. 3b |
| `src/analysis/stopping_rules.py` | fixed budgets, escalation and other stopping rules | Section 7.4, Table 5 |
| `src/analysis/cap_and_policies.py` | the cap, refusal and all policies together | Section 7.5, Fig. 5 |
| `src/analysis/audit.py` | the audit of a surrogate | Section 7.6, Table 6 |
| `ibm/noise_models/noisy_devices.py` | noise models of three IBM processors | Section 7.7, Fig. 6 |
| `ibm/noise_models/learned_shrinkage.py` | shrinkage factor learned online, coherent errors | Section 7.7, Fig. 6 |
| `ibm/recorded_shots/replay_recorded.py` | recorded shots of seven IBM processors | Section 7.8, Fig. 7 |
| `src/analysis/weighted_readouts.py` | readouts that weight several qubits | Section 7.9, Fig. 8 |
| `src/analysis/more_qubits.py` | circuits with 4 to 16 qubits | Section 7.10, Table 7 |
| `src/analysis/four_classes.py` | training and shots with four classes | Section 7.11, Table 8, Fig. 9a |
| `src/analysis/two_settings.py` | training and shots with two measurement settings | Section 7.12, Fig. 9b |
| `src/analysis/drift.py` | devices that drift, single and running audit | Section 7.13, Table 9, Fig. 9d |
| `src/analysis/batches.py` | tests planned by the surrogate when a batch costs time | Section 7.14, Fig. 9c |
| `src/reporting/make_numbers.py` | every number of the paper | `results/numbers.json` |
| `src/reporting/make_tables.py` | the CSV files | `results/tables`, `results/raw` |
| `src/reporting/make_figures.py` | the figures | `figures` |

## Run

Python 3.13 and the C compiler `gcc` are needed. The first import compiles `qcore.c`.

```
pip install -r requirements.txt
bash run_all.sh
```

The data sets are public and have to be downloaded first. `data/README.md` lists the sources, file names and checksums.

The whole study takes about five hours on two CPU cores and needs no GPU. Half of that time is training. The trained parameters are part of this repository, and one command turns them back into the models that the scripts read:

```
python -m src.training.parameters restore
```

`run_all.sh` skips models and shot counts that exist in `cache`, so an interrupted run can be started again. Every step also runs alone from this folder, for example `python -m src.analysis.audit`. The checks need no data:

```
python -m tests.checks
```

## IBM processors

`ibm/noise_models` rebuilds the noise of the processors `ibm_fez`, `ibm_torino` and `ibm_sherbrooke` from the calibration data in `qiskit-ibm-runtime`.

`ibm/recorded_shots` reads the shots that Martina et al. (2022) recorded on seven IBM processors, in the order in which they were taken.

`ibm/hardware` repeats the readout on a processor of your choice. It reads two classifiers with four qubits at 100 test inputs each and keeps every shot in its order. `replay.py` then stops each reading as the rules of the paper would have done, and reports the shots per input, the missing and the wrong answers and the shrinkage factor of the processor.

```
python -m ibm.hardware.run_on_ibm --simulate
python -m ibm.hardware.replay results/ibm/shots_fake_fez.npz
```

The first command is a test on a noise model and needs no account. Without `--simulate` the script uses the least busy processor of your plan, and `--backend` selects another one. Your account key has to be saved once on your own computer with `QiskitRuntimeService.save_account`. Please keep the key out of this repository.

The files in `results/ibm` come from the simulated test and not from a processor.

## Citation

Version 1.0.0 is archived on Zenodo, and `CITATION.cff` holds the same reference in machine-readable form.

A. K. Thakur and R. Mehta, A surrogate-guided framework for shot-efficient measurement and error-bounded decisions in quantum classifiers: code and results, Zenodo, version 1.0.0, 2026, https://doi.org/10.5281/zenodo.25601013

Users of the recorded shots please also cite Martina et al., Quantum Machine Intelligence 4, 8 (2022), https://doi.org/10.1007/s42484-022-00066-0.

## Licence

The code and the results are available under the MIT licence in `LICENSE`. The data sets keep the licences of their sources.
