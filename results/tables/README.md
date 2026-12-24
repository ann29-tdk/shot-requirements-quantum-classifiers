# Tables of the paper

## Table 1. The six tasks

`table1_tasks.csv`

| Task | Training inputs | Validation inputs | Test inputs | Accuracy of the circuits (%) | Accuracy of logistic regression (%) | Accuracy of the perceptron (%) | Median margin | Margin below 0.05 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST 4/9 | 10,612 | 1,179 | 1,991 | 95.6 | 94.6 | 98.1 | 0.46 | 1.7 |
| Fashion-MNIST | 10,800 | 1,200 | 2,000 | 82.5 | 82.1 | 84.0 | 0.37 | 6.8 |
| KMNIST | 10,800 | 1,200 | 2,000 | 92.2 | 90.5 | 96.0 | 0.46 | 2.8 |
| BreastMNIST | 546 | 78 | 156 | 79.3 | 78.8 | 81.3 | 0.30 | 6.3 |
| PneumoniaMNIST | 4,708 | 524 | 624 | 82.6 | 82.2 | 82.3 | 0.48 | 2.9 |
| WDBC | 358 | 40 | 171 | 96.9 | 96.9 | 96.1 | 0.48 | 1.3 |

## Table 2. Circuit architectures

`table2_circuits.csv`

| Name | Qubits | Uploads | Layers per block | Trained angles | Surrogate terms | Two-qubit gates after compilation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4L1 | 4 | 1 | 3 | 36 | 81 | 32 |
| Q4L3 | 4 | 3 | 1 | 36 | 2,401 | 36 |
| Q6L2 | 6 | 2 | 2 | 72 | 15,625 | 78 |
| Q8L1 | 8 | 1 | 3 | 72 | 6,561 | 81 |

## Table 3. Surrogates of different quality

`table3_surrogates.csv`

| Surrogate | Regret (nats) | Same label (%) | Shots per input, w=1 | Shots per input, w=0.8 |
| --- | ---: | ---: | ---: | ---: |
| Exact | 0 | 100.0 | 71.3 | 71.9 |
| Three-angle products | 0.0006 | 99.7 | 71.7 | 71.9 |
| Two-angle products | 0.0036 | 99.2 | 76.3 | 73.8 |
| Learned from 64 shots | 0.0092 | 98.2 | 87.2 | 76.2 |
| Single angles | 0.024 | 97.0 | 97.4 | 77.9 |
| Trained on class labels | 0.053 | 95.5 | 133 | 80.7 |
| Underconfident | 0.119 | 100.0 | 97.1 | 87.9 |
| Overconfident | 0.190 | 100.0 | 233 | 85.1 |
| Flipped | 2.50 | 0.0 | 1,024 | 80.1 |

## Table 4. Mean shots per input

`table4_shots.csv`

| Task | Seven looks, Hoeffding | Seven looks, group sequential | Seven looks, no surrogate | Seven looks, hedged | Every shot, no surrogate | Every shot, hedged | Every shot, exact surrogate | No answer, group sequential (%) | No answer, hedged (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST 4/9 | 67.7 | 51.5 | 61.2 | 55.2 | 43.4 | 39.3 | 38.9 | 1.5 | 1.6 |
| Fashion-MNIST | 189 | 143 | 178 | 159 | 137 | 123 | 122 | 5.8 | 6.2 |
| KMNIST | 92.0 | 70.4 | 85.1 | 76.5 | 62.6 | 56.4 | 55.9 | 2.4 | 2.5 |
| BreastMNIST | 198 | 147 | 185 | 163 | 139 | 125 | 124 | 5.5 | 5.9 |
| PneumoniaMNIST | 93.5 | 71.7 | 87.0 | 78.2 | 64.0 | 57.6 | 57.1 | 2.4 | 2.6 |
| WDBC | 53.4 | 41.2 | 48.0 | 43.8 | 33.2 | 30.2 | 29.8 | 1.1 | 1.1 |
| All | 116 | 87.6 | 107 | 95.9 | 79.9 | 71.9 | 71.3 | 3.1 | 3.3 |

## Table 5. Stopping rules without and with a certificate

`table5_stopping_rules.csv`

| Rule | Shots per input | Wrong label, mean (%) | Inputs with an error above 1% (%) | No answer (%) | Class accuracy (%) | Certificate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed budget, 128 shots | 128 | 1.29 | 7.4 | 0 | 88.1 | no |
| Fixed budget, 1,024 shots | 1,024 | 0.47 | 2.7 | 0 | 88.2 | no |
| Escalation, 95% margins | 148 | 0.55 | 3.6 | 0 | 88.2 | no |
| Escalation, 99% margins | 161 | 0.48 | 2.8 | 0 | 88.2 | no |
| Wald's test for margins of 0.05 | 49.3 | 0.51 | 3.6 | 0.2 | 88.2 | no |
| Posterior probability of 99% | 43.6 | 0.28 | 6.2 | 1.7 | 88.7 | no |
| Hedged bet, majority at the cap | 71.9 | 0.49 | 2.8 | 0 | 88.2 | no |
| One look at 1,024 shots | 1,024 | 0.004 | 0 | 2.7 | 89.1 | yes |
| Empirical Bernstein | 99.3 | 0.001 | 0 | 4.8 | 89.7 | yes |
| Hoeffding, seven looks | 116 | <0.001 | 0 | 4.2 | 89.6 | yes |
| Group sequential, seven looks | 87.6 | 0.009 | 0 | 3.1 | 89.2 | yes |
| Bet, population margins known | 83.6 | 0.020 | 0 | 4.3 | 89.6 | yes |
| Normal mixture | 80.5 | 0.007 | 0 | 3.7 | 89.4 | yes |
| Bet without a surrogate | 79.9 | 0.024 | 0 | 4.0 | 89.5 | yes |
| Hedged bet on the exact surrogate | 71.9 | 0.024 | 0 | 3.3 | 89.3 | yes |

## Table 6. Audits with 500 inputs

`table6_audit.csv`

| Surrogate | Same label (%) | Answered by the surrogate (%) | Shots per input before | Shots per input after | Violations (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact | 100.0 | 94.6 | 69.1 | 42.1 | 0.0 |
| Three-angle products | 99.9 | 94.3 | 69.8 | 43.3 | 0.0 |
| Two-angle products | 99.4 | 92.8 | 70.4 | 46.9 | 0.1 |
| Learned from 64 shots | 98.6 | 87.6 | 72.5 | 52.9 | 0.4 |
| Single angles | 97.5 | 83.4 | 74.3 | 58.1 | 1.3 |
| Trained on class labels | 96.1 | 71.9 | 76.8 | 63.5 | 1.4 |

## Table 7. Circuits with 4 to 16 qubits

`table7_more_qubits.csv`

| Qubits | Angles per product | Surrogate terms | Regret (nats) | Same label (%) | Shots, truncated surrogate | Shots, exact surrogate | Shots, no surrogate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 9 | 0.019 | 98.2 | 57.8 | 53.9 | 60.1 |
| 4 | 2 | 33 | 0.0032 | 99.6 | 54.8 | 53.9 | 60.1 |
| 4 | 3 | 65 | 0.0003 | 99.9 | 54.0 | 53.9 | 60.1 |
| 8 | 1 | 17 | 0.022 | 97.8 | 54.5 | 50.3 | 56.2 |
| 8 | 2 | 129 | 0.0046 | 99.5 | 51.4 | 50.3 | 56.2 |
| 8 | 3 | 577 | 0.0006 | 99.9 | 50.5 | 50.3 | 56.2 |
| 10 | 1 | 21 | 0.013 | 98.7 | 62.1 | 58.5 | 64.9 |
| 10 | 2 | 201 | 0.0014 | 99.9 | 58.9 | 58.5 | 64.9 |
| 10 | 3 | 1,161 | <0.0001 | 100.0 | 58.5 | 58.5 | 64.9 |
| 12 | 1 | 25 | 0.014 | 98.4 | 57.1 | 53.8 | 60.0 |
| 12 | 2 | 289 | 0.0021 | 99.8 | 54.6 | 53.8 | 60.0 |
| 12 | 3 | 2,049 | 0.0001 | 100.0 | 53.9 | 53.8 | 60.0 |
| 16 | 1 | 33 | 0.016 | 98.5 | 63.9 | 60.0 | 66.3 |
| 16 | 2 | 513 | 0.0007 | 99.8 | 60.2 | 60.0 | 66.3 |
| 16 | 3 | 4,993 | <0.0001 | 99.9 | 60.0 | 60.0 | 66.3 |

## Table 8. Four classes

`table8_four_classes.csv`

| Task | Accuracy (%) | Same label (%) | Shots, no surrogate | Shots, exact surrogate | Shots, two-angle products | Shots, overconfident surrogate | No answer (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 87.3 | 98.8 | 150 | 132 | 134 | 158 | 6.8 |
| Fashion-MNIST | 69.1 | 98.0 | 272 | 240 | 244 | 285 | 13.2 |
| KMNIST | 72.4 | 97.7 | 211 | 186 | 190 | 221 | 10.2 |
| All | 76.3 | 98.2 | 211 | 186 | 189 | 222 | 10.1 |

## Table 9. Devices whose trained angles move after half of 20,000 inputs

`table9_drift.csv`

| Move of the angles (rad) | Changed labels (%) | One audit, wrong labels | One audit, streams above the allowance (%) | One audit, shots per input | Running audit, wrong labels | Running audit, streams above the allowance (%) | Running audit, shots per input | No audit, shots per input |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0 | 0 | 0.0 | 42.1 | 0 | 0.0 | 51.6 | 69.1 |
| 0.1 | 1.7 | 30 | 1.4 | 40.2 | 1 | 0.0 | 56.8 | 75.6 |
| 0.2 | 3.8 | 189 | 33.0 | 37.9 | 7 | 0.0 | 79.2 | 104 |
| 0.4 | 22.0 | 1,946 | 90.2 | 38.2 | 26 | 0.0 | 282 | 298 |
