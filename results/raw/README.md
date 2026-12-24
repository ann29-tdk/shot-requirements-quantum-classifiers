# Results behind the tables and figures

Rows are means over the test inputs of one trained circuit unless stated otherwise. `task`, `circuit` and `seed` name the circuit. Shots are averages per input at a level of 1% and a cap of 1,024 shots.

The surrogates have these names:

| Name | Surrogate |
|---|---|
| `exact` | the circuit's own probability |
| `order1`, `order2`, `order3` | products of functions of at most one, two or three angles |
| `shots64` | learned from 64 shots for each of 2,000 training inputs |
| `twin` | logistic regression trained on the class labels |
| `flat3`, `sharp3` | the exact log-odds divided or multiplied by three, which makes the surrogate underconfident or overconfident |
| `flipped` | the exact probability with the two labels exchanged |

| File | Content and columns |
|---|---|
| `one_input.csv` | shots against the probability of the likelier outcome |
| `levels_one_input.csv`, `levels_all_inputs.csv` | shots at other error levels, for one input against the floor and as means over all test inputs |
| `rules_one_qubit.csv` | shots of Hoeffding's inequality (`hoeff7`), the group sequential design (`gs7`), the bet without a surrogate (`mix`), hedged (`hedge`) and with the exact surrogate alone (`exact`). The ending `7` means seven looks, `_un` the percentage of inputs without an answer |
| `surrogates.csv` | for every surrogate its regret in nats (`regret`), the share of equal labels (`agree`) and the shots at w = 1 (`w1`) and w = 0.8 (`w8`) |
| `prediction.csv` | exact shots and shots predicted from drift and variance |
| `hedge_weight.csv` | shots against the hedge weight |
| `stopping_rules.csv` | shots, mean probability of a wrong label (`wrong`), share of inputs where it exceeds 1% (`above`), its maximum (`worst`), share without an answer (`none`) and accuracy on the true class labels among the answered inputs |
| `cap.csv` | shots against the cap `T` without a surrogate, hedged and with refusal, the share refused and the density `f0` of the margin at zero |
| `policies.csv` | shots and share of labelled inputs for four policies: A without a surrogate, B with stakes, C with stakes and refusal, D with stakes, refusal and audit |
| `audit.csv` | share of inputs left to the surrogate (`skip`), shots per input afterwards (`rest`), cost of the audit (`audit`) and share of audits after which the risk exceeded `eps` (`violated`) |
| `devices.csv` | shrinkage of the margins (`eta`), two-qubit gates (`n2`) and shots without a surrogate, with one that knows the device (`oracle`), with the ideal one at w = 1 and 0.8, and with a shrinkage factor learned online |
| `learned_factor.csv` | the learned factor with coherent errors of growing `strength`: shots, share of changed labels and the shortfall of the capital in nats (`short`) |
| `recorded_shots.csv` | computed from the data of Martina et al. (2022, CC BY 4.0), one row for each processor, step and reading: probability on the ideal circuit and frequency on the processor, shrinkage (`eta`), spread of the frequency between jobs relative to shot noise (`drift`), correlation of successive shots (`lag1`), and mean shots without a surrogate (`none`), with the ideal one at w = 1 (`alone`) and 0.8 (`hedged`), with the frequencies of the first job (`first`), with a shrinkage factor learned online (`learned`) and with the frequency of the same job (`own`). `shuffled` belongs to shuffled shots and `_exact` to independent ones |
| `recorded_shots_wrong.csv` | inputs and wrong answers of every rule on the recorded shots, by the margin on the processor |
| `readouts.csv` | accuracy, log loss, sum of the absolute weights and shots for three readouts |
| `readouts_worst_inputs.csv` | the 40 inputs with the most wrong answers in 400 runs (`first`), read again with 40,000 new runs (`again`) |
| `sizes.csv` | truncated surrogates of 4 to 16 qubits. `order` 0 is the bet without a surrogate and -1 the exact surrogate |
| `four_classes.csv` | accuracy, share of inputs on which the surrogate of two-angle products names the same class (`agree`), shots of the strike-off rule with four kinds of stakes, shares without an answer (`_open`), mean and largest share of wrong answers (`_wrong`, `_worst`) |
| `four_classes_worst_inputs.csv` | the 40 inputs with the most wrong answers in 1,000 runs (`first`), read again with 40,000 new runs (`again`) |
| `number_of_classes.csv` | shots for one input whose two leading classes have the probabilities 0.5 and 0.3, against the number of classes |
| `two_settings.csv` | shots, shares without an answer, the largest probability of a wrong answer (`_wrong`, 10,000 runs) and the median ratio of the shots to the floor (`_ratio`) for five ways to read a sum of a Z part and an X part, the information that the best allocation allows (`floor`, in shots) and the ratio of the two standard deviations (`spread`) |
| `drift.csv` | shots, share of inputs that the surrogate answered, wrong labels and share of streams above the allowance (`exceeded`) for one audit and for a running audit |
| `batch_cost.csv` | cost of an input when each batch costs `c` shots on top, for the best single test (`common`) and for tests chosen by five surrogates |
| `classical_models.csv` | test accuracy of logistic regression (`lr`) and of a perceptron (`mlp`) |
| `run_time.csv` | microseconds per input for the exact surrogates and for the stopping law |
