# Thesis results and methods

[Thesis overview](../README.md) · [Original PDF](../thesis/Matthias-Tichy-2023.pdf) · [Pruning results](table-4-4.csv)

Matthias Tichy, *Harnessing the Power of Pruning and Learnable Activations in Transformer Networks*. B.Sc. thesis, TU Darmstadt, Department of Computer Science, Artificial Intelligence and Machine Learning Lab, 2 October 2023.

The tables below follow the 2023 thesis. CSV files report accuracies as fractions and pruning and acceleration as percentages. Changes in accuracy are in percentage points (pp).

## Experimental setup

[Table 3.1 and Sections 4.1–4.2](../thesis/Matthias-Tichy-2023.pdf) · PyTorch Lightning · Seed 42 · Batch size 64 · Gradient norm limit 1.0

| Setting | Experiment 1 · Activation choice | Experiment 2 · Pruning and compression |
| :--- | :--- | :--- |
| Model | SimpleViT S · 28.6M parameters | SimpleViT L · 101M parameters |
| Blocks / heads per block | 6 / 12 | 12 / 16 |
| Model width / head width | 768 / 64 | 1,024 / 64 |
| Initial FFN width | 1,536 | 2,048 |
| Data | Fashion-MNIST, CIFAR-10, SVHN, Imagenette | Imagenette |
| Activations | ReLU, GELU, SiLU, rational | Rational, GELU |
| Initial training | 15 epochs per run with Adam | 80 epochs |
| Model learning rate | 0.000035 · ×0.7 every epoch | 0.000025 · ×0.7 every 10 epochs |
| Rational learning rate | 0.01 · ×0.8 every 2 epochs | 0.01 · ×0.8 every 5 epochs |
| Pruning | — | 25 epochs per round, including 10 epochs of linear warm-up |
| After compression | — | 80 epochs, plus a separate GELU comparison without retraining |

![Image patches feed a SimpleViT block with self-attention and a fixed or learnable activation, followed by mean pooling and classification.](../assets/architecture.svg)

## Table 4.1 · Initializing the rational activation

[CSV](table-4-1.csv) · p. 35 · SimpleViT S · Imagenette

In a separate rational coefficient initialization test on Imagenette, normal initialization reached 68.0% validation accuracy and coefficients initialized to approximate GELU reached 67.2%. Both results use rational activations.

| Initial coefficients | Train accuracy | Validation loss | Validation accuracy |
| :--- | ---: | ---: | ---: |
| GELU approximation | 66.8% | 0.781 | 67.2% |
| `torch.randn` | 67.3% | 0.764 | 68.0% |

*Table 4.1 and the results text on p. 35 identify Imagenette for the initialization test, while the setup on p. 32 says CIFAR-10. I follow the table.*

## Table 4.2 · Comparing activations

[CSV](table-4-2.csv) · p. 37 · SimpleViT S

| Dataset | Activation | Train accuracy | Validation loss | Validation accuracy |
| :--- | :--- | ---: | ---: | ---: |
| Fashion-MNIST | ReLU | 87.1% | 0.335 | 87.7% |
| Fashion-MNIST | GELU | 86.8% | 0.332 | 87.7% |
| Fashion-MNIST | SiLU | 86.2% | 0.342 | 87.2% |
| Fashion-MNIST | Rational | 94.1% | 0.414 | 88.6% |
| CIFAR-10 | ReLU | 58.4% | 1.13 | 56.8% |
| CIFAR-10 | GELU | 58.4% | 1.12 | 57.2% |
| CIFAR-10 | SiLU | 56.3% | 1.16 | 55.9% |
| CIFAR-10 | Rational | 74.9% | 1.1 | 59.9% |
| SVHN | ReLU | 88.9% | 0.542 | 85.1% |
| SVHN | GELU | 89.2% | 0.533 | 85.2% |
| SVHN | SiLU | 86.8% | 0.528 | 84.2% |
| SVHN | Rational | 94.0% | 0.771 | 85.0% |
| Imagenette | ReLU | 52.2% | 1.17 | 56.9% |
| Imagenette | GELU | 53.1% | 1.15 | 57.4% |
| Imagenette | SiLU | 52.3% | 1.13 | 56.4% |
| Imagenette | Rational | 59.7% | 1.03 | 62.3% |

On SVHN, rational training accuracy reached 94.0% while validation accuracy was 85.0%. Validation loss was 0.771, compared with 0.533 for GELU, showing why accuracy alone gives an incomplete picture.

I measured rational activations taking 1.68× as long per epoch as ReLU on CIFAR-10. Figure 4.15 is titled SimpleViT M, while page 40 describes SimpleViT S.

## Table 4.3 · Dense baselines

[CSV](table-4-3.csv) · p. 44 · SimpleViT L · Imagenette · 80 epochs

| Activation | Train accuracy | Validation loss | Validation accuracy | Parameters | FFN width |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Rational | 88.9% | 0.743 | 76.2% | 101M | 2,048 |
| GELU | 81.2% | 0.777 | 74.0% | 101M | 2,048 |

## Table 4.4 · Pruning and compression

[CSV](table-4-4.csv) · p. 45 · SimpleViT L · Imagenette · Validation accuracy

**After pruning** includes the recovery epochs in each pruning round. **Compact + 80 epochs** includes the extra training after compression. **Change vs. dense** uses the compact result minus the corresponding Table 4.3 baseline.

| FFN pruned | Activation | After pruning | Compact + 80 epochs | Change vs. dense (pp) | Params | Width |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 85% | Rational | 75.5% | 77.3% | +1.1 | 58.7M | 307 |
| 85% | GELU | 75.8% | 76.4% | +2.4 | 58.7M | 307 |
| 89% | Rational | 74.9% | 77.7% | +1.5 | 56.7M | 225 |
| 89% | GELU | 75.5% | 76.7% | +2.7 | 56.7M | 225 |
| 90% | Rational | 75.0% | 77.4% | +1.2 | 56.2M | 205 |
| 90% | GELU | 75.6% | 76.7% | +2.7 | 56.2M | 205 |
| 92% | Rational | 74.3% | 77.3% | +1.1 | 55.2M | 164 |
| 92% | GELU | 75.5% | 76.3% | +2.3 | 55.2M | 164 |
| 94% | Rational | 74.2% | 77.2% | +1.0 | 54.2M | 123 |
| 94% | GELU | 75.3% | 76.7% | +2.7 | 54.2M | 123 |
| 96% | Rational | 74.1% | 77.2% | +1.0 | 53.2M | 82 |
| 96% | GELU | 75.1% | 76.2% | +2.2 | 53.2M | 82 |
| 98% | Rational | 73.4% | 76.1% | −0.1 | 52.2M | 41 |
| 98% | GELU | 74.9% | 76.3% | +2.3 | 52.2M | 41 |
| 99% | GELU | 74.6% | 76.2% | +2.2 | 51.7M | 20 |

**Original training curves** · [Rational, Figure 4.16](../assets/figure-4-16-rational.png) · [GELU, Figure 4.17](../assets/figure-4-17-gelu.png)

At every GELU pruning level, validation accuracy dipped after the first retraining epoch and then recovered. For rational activations, this pattern appeared only at 90% and 92%.

In Figure 4.16, the blue curve for 89% pruning ends near 0.777 at epoch 80, or 77.7% validation accuracy. The dashed line at 0.762 marks the 76.2% unpruned baseline. Each color identifies a fixed pruning percentage.

*I use Table 4.4 on p. 45 for 77.7% at 89% pruning and rational FFN width 41 at 98%. Adjacent prose on p. 44 says 77.3% and width 40. For GELU at 96%, the table prints a difference of +0.023, while 0.762 minus 0.740 is +0.022. The CSV preserves the printed value.*

## Table 4.5 · Forward-pass measurements

[CSV](table-4-5.csv) · p. 46 · SimpleViT L · Reported percentages

Relative CUDA acceleration was measured for a single forward pass against the respective dense baseline. It does not establish which activation had lower absolute latency.

| FFN pruned | Activation | Forward-pass acceleration | Parameter reduction |
| ---: | :--- | ---: | ---: |
| 85% | Rational | 48.72% | 41.88% |
| 89% | Rational | 51.48% | 43.88% |
| 90% | Rational | 52.02% | 44.36% |
| 92% | Rational | 54.65% | 45.35% |
| 94% | Rational | 55.21% | 46.34% |
| 96% | Rational | 55.65% | 47.33% |
| 98% | Rational | 56.49% | 48.32% |
| 85% | GELU | 23.13% | 41.88% |
| 89% | GELU | 24.56% | 43.88% |
| 89% | GELU | 25.02% | 44.36% |
| 92% | GELU | 26.06% | 45.35% |
| 94% | GELU | 26.34% | 46.34% |
| 96% | GELU | 26.51% | 47.33% |
| 98% | GELU | 27.08% | 48.32% |
| 99% | GELU | 27.88% | 51.18% |

*Tables 4.5 and 4.6 each print 89% twice for GELU. Both rows retain the original label. Table 4.5 prints 51.18% reduction at 99% GELU, while the rounded counts of 51.7M and 101M imply a reduction of about 48.81%.*

## Table 4.6 · GELU with and without retraining

[CSV](table-4-6.csv) · p. 48 · Compact SimpleViT L · Validation accuracy

| FFN pruned | With retraining | Without retraining | Printed Δ (pp) | Recalculated Δ (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 85% | 76.4% | 77.4% | +1.0 | +1.0 |
| 89% | 76.7% | 76.1% | −0.6 | −0.6 |
| 89% | 76.7% | 76.1% | −0.6 | −0.6 |
| 92% | 76.3% | 75.8% | −0.5 | −0.5 |
| 94% | 76.7% | 76.3% | −0.4 | −0.4 |
| 96% | 76.2% | 78.1% | +2.1 | +1.9 |
| 98% | 76.3% | 77.0% | +1.4 | +0.7 |
| 99% | 76.2% | 77.3% | +1.1 | +1.1 |

Δ is validation accuracy without post-compression retraining minus accuracy with it. The CSV preserves the differences as printed.

## Scope of the CPU example

Section 4.1.3 on page 34 describes five numerator and four denominator coefficients. The archived default `RationalsModel` in `rationals.py` allocates four numerator and four denominator coefficients. The [CPU example](../src/model.py) follows that code path, so it illustrates the method without reconstructing every recorded training run.

## Selected references

- Alejandro Molina, Patrick Schramowski and Kristian Kersting. [Padé Activation Units](https://arxiv.org/abs/1907.06732). Thesis reference [20].
- Jonathan Frankle and Michael Carbin. [The Lottery Ticket Hypothesis](https://arxiv.org/abs/1803.03635).
- Phil Wang. [vit-pytorch](https://github.com/lucidrains/vit-pytorch) · SimpleViT · [MIT notice](../ACKNOWLEDGMENTS.md) · Thesis reference [42].
