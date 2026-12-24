set -eo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1

run() {
    mkdir -p "$(dirname "outputs/$1")"
    python -m "${@:2}" | tee "outputs/$1.txt"
}

run tests/checks tests.checks

run training/one_measured_qubit src.training.models Q4L1,Q4L3,Q6L2,Q8L1 10 one
run training/weighted_readouts src.training.models Q4L3,Q8L1 10 unit,free
run training/ten_and_twelve_qubits src.training.models Q10L1,Q12L1 3 one mnist49,kmnist56,pneumonia 1000
run training/sixteen_qubits src.training.models Q16L1 3 one mnist49,kmnist56,pneumonia 1000
run training/parameters src.training.parameters save

run analysis/one_qubit src.analysis.one_qubit Q4L1,Q4L3,Q6L2,Q8L1 10
run analysis/shot_curves src.analysis.shot_curves
run analysis/levels_and_weights src.analysis.levels_and_weights
run analysis/predicted_shots src.analysis.predicted_shots
run analysis/stopping_rules src.analysis.stopping_rules
run analysis/cap_and_policies src.analysis.cap_and_policies
run analysis/audit src.analysis.audit
run analysis/weighted_readouts src.analysis.weighted_readouts Q4L3,Q8L1 10
run analysis/more_qubits src.analysis.more_qubits
run analysis/four_classes src.analysis.four_classes
run analysis/two_settings src.analysis.two_settings
run analysis/drift src.analysis.drift
run analysis/batches src.analysis.batches
run analysis/classical_models src.analysis.classical_models

run ibm/noisy_devices ibm.noise_models.noisy_devices Q4L1,Q4L3,Q8L1 5
run ibm/learned_shrinkage ibm.noise_models.learned_shrinkage
run ibm/reader ibm.recorded_shots.reader
run ibm/replay_recorded ibm.recorded_shots.replay_recorded
run ibm/export_models ibm.hardware.export_models
run ibm/run_on_ibm_simulated ibm.hardware.run_on_ibm --simulate
run ibm/replay_simulated ibm.hardware.replay results/ibm/shots_fake_fez.npz

run reporting/make_numbers src.reporting.make_numbers
run reporting/make_tables src.reporting.make_tables
run reporting/make_figures src.reporting.make_figures
