# Figures

`python -m src.reporting.make_figures` draws all figures. The PDF files are vector graphics, the PNG files have 300 dpi.

## Fig. 1

A surrogate that bets on the shots of a circuit. (a) The readout, from the input to the certified answer. (b) One circuit block. (c) One simulated run for an input with p = 0.75, read by two bettors.

![Fig. 1](fig1_scheme.png)

## Fig. 2

Shots for one input at a level of 1%. (a) Average number of shots against the probability of the likelier outcome. (b) The same numbers multiplied by the information per shot.

![Fig. 2](fig2_one_input.png)

## Fig. 3

What a wrong surrogate costs. (a) Shots against the stake relative to the best stake. (b) Shots against the hedge weight w. (c) Shots for surrogates of different quality. (d) Exact shots against the prediction from drift and variance.

![Fig. 3](fig3_wrong_surrogate.png)

## Fig. 4

Six tasks. (a) Mean shots per input for each task and rule. (b) Share of all shots that is spent on the inputs with the smallest margins.

![Fig. 4](fig4_tasks.png)

## Fig. 5

All inputs of a task together. (a) Mean shots per input against the cap, with and without refusal of hopeless inputs. (b) Mean shots per input as the surrogate takes on more work.

![Fig. 5](fig5_population.png)

## Fig. 6

Noise models of three IBM processors. (a) Factor by which the processor shrinks the margins, against the number of two-qubit gates. (b) Shots against the margin on the ideal circuit.

![Fig. 6](fig6_devices.png)

## Fig. 7

Recorded shots of seven IBM processors. (a) Mean shots of every reading against the exact mean for independent shots. (b) Mean shots relative to the rule without a surrogate.

![Fig. 7](fig7_recorded.png)

## Fig. 8

Three readouts of the same circuits. (a) Median shots against the information per shot. (b) Median shots against the confidence that the model displays.

![Fig. 8](fig8_readouts.png)

## Fig. 9

Beyond two classes, one setting and a fixed device. (a) Four classes. (b) Two measurement settings. (c) Batches that cost time. (d) A device that drifts.

![Fig. 9](fig9_extensions.png)

## Graphical abstract

![Graphical abstract](graphical_abstract.png)
