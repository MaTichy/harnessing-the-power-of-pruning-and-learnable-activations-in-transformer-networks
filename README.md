# Harnessing the Power of Pruning and Learnable Activations in Transformer Networks

**Matthias Tichy** · B.Sc. Cognitive Science · TU Darmstadt · 2 October 2023

[Full thesis · PDF, 68 pages](thesis/Matthias-Tichy-2023.pdf) · [All six results tables and source notes](results/README.md) · [CPU example](#cpu-example)

**How much can a smaller transformer reduce inference cost while maintaining accuracy?**

I started with the energy and computing costs of running large language models repeatedly after training. Masking individual weights can leave dense matrix multiplications as large as before. I asked whether physically removing entire hidden channels could reduce work on each forward pass.

SimpleViT, a vision transformer, let me test the idea with the computing resources available for my thesis. Each feed-forward network (FFN) has a hidden layer that can shrink without changing the size of the vectors passed between blocks.

## Experiment 1 · Which activations should I test during pruning?

Prior work on pruned ResNet-101 models suggested that a learnable activation might help a narrower layer regain accuracy in fewer steps. I used an existing rational activation based on [Padé Activation Units](https://arxiv.org/abs/1907.06732) by Molina, Schramowski and Kersting. The model learns the shape of the curve by adjusting the coefficients of two polynomials.

**Should the curve start close to GELU or learn from random coefficients?** In a separate [initialization test](results/table-4-1.csv) on Imagenette, SimpleViT S reached 68.0% validation accuracy with normally distributed coefficients and 67.2% with coefficients fitted to approximate GELU.

I kept the random initialization and compared the rational activation with ReLU, GELU and SiLU. I trained SimpleViT S for 15 epochs per run using Adam.

**Validation accuracy** · [Table 4.2, p. 37](results/table-4-2.csv)

| Dataset | ReLU | GELU | SiLU | Rational |
| :--- | ---: | ---: | ---: | ---: |
| Fashion-MNIST | 87.7% | 87.7% | 87.2% | **88.6%** |
| CIFAR-10 | 56.8% | 57.2% | 55.9% | **59.9%** |
| SVHN | 85.1% | **85.2%** | 84.2% | 85.0% |
| Imagenette | 56.9% | 57.4% | 56.4% | **62.3%** |

The rational activation led on three datasets and GELU led on SVHN. I chose both for the pruning experiment. On CIFAR-10, an epoch with rational activations took 1.68 times as long as one with ReLU (Figure 4.15). A model that converged in fewer epochs could still take longer to train.

## Experiment 2 · How much FFN width could I remove without losing accuracy?

I moved to SimpleViT L, a 101M-parameter model, and trained it on Imagenette, a 10-class ImageNet subset. After 80 epochs with seed 42 and a batch size of 64, [validation accuracy](results/table-4-3.csv) was **76.2% with the rational activation** and **74.0% with GELU**.

### How could I turn a masked network into a smaller dense one?

Inspired by Frankle and Carbin’s [lottery ticket hypothesis](https://arxiv.org/abs/1803.03635), I aimed to retrain surviving paths from their original initialization. In each round, I ranked rows of the first FFN matrix and columns of the second by their L1 norms and masked those with the smallest norms. I then retrained for 25 epochs, including 10 epochs of linear warm-up.

After pruning, I copied the surviving rows and columns into smaller dense matrices. All 12 blocks retained a model width of 1,024 and 16 attention heads. For the main comparison, I trained the compact models for another 80 epochs.

![Schematic three-frame loop of two weight matrices. It marks 90% of 50 hidden rows and columns for pruning, then packs five surviving coordinates into smaller matrices.](assets/matrix_animation10.gif)

*Original thesis animation · The middle frame shows 90% pruning. The final frame packs the five remaining rows and columns into smaller matrices.*

**Validation accuracy on Imagenette** · [Table 4.4, p. 45](results/table-4-4.csv)

The pruning percentage applies to the FFN hidden channels. Each arrow shows **after iterative pruning and recovery → after compression and 80 more epochs**. A dash means no reported value.

| FFN pruned | FFN width | Parameters | Rational | GELU |
| ---: | ---: | ---: | ---: | ---: |
| Dense | 2,048 | 101M | 76.2% | 74.0% |
| 85% | 307 | 58.7M | 75.5% → 77.3% | 75.8% → 76.4% |
| 89% | 225 | 56.7M | 74.9% → 77.7% | 75.5% → 76.7% |
| 90% | 205 | 56.2M | 75.0% → 77.4% | 75.6% → 76.7% |
| 92% | 164 | 55.2M | 74.3% → 77.3% | 75.5% → 76.3% |
| 94% | 123 | 54.2M | 74.2% → 77.2% | 75.3% → 76.7% |
| 96% | 82 | 53.2M | 74.1% → 77.2% | 75.1% → 76.2% |
| 98% | 41 | 52.2M | 73.4% → 76.1% | 74.9% → 76.3% |
| 99% | 20 | 51.7M | — | 74.6% → 76.2% |

![Rational and GELU panels compare validation accuracy after pruning and retraining versus 80 additional compact-training epochs. Dashed lines mark unpruned baselines. At 98% pruning, Rational rises from 73.4% to 76.1%, versus 76.2% unpruned.](assets/pruning-accuracy.svg)

[View the plotting script](figures/plot.py)

At **98% FFN pruning**, the hidden width fell from 2,048 to 41 channels and the whole model shrank from **101M to 52.2M parameters**. After retraining, the rational model reached **76.1%** validation accuracy, 0.1 percentage points below its original baseline. The rational model had higher final accuracy at every tested level from 85% through 96%. At 98%, GELU narrowly led with 76.3%.

### What happened during retraining?

Validation accuracy dipped after the first epoch and then recovered in every GELU run. With rational activations, this pattern appeared only at 90% and 92% pruning (Section 5.1).

| Rational · Figure 4.16 | GELU · Figure 4.17 |
| :---: | :---: |
| <a href="assets/figure-4-16-rational.png"><img src="assets/figure-4-16-rational.png" alt="Original Fig. 4.16, validation curves for compact rational SimpleViT L. The 90% and 92% curves dip after the first epoch." width="380"></a> | <a href="assets/figure-4-17-gelu.png"><img src="assets/figure-4-17-gelu.png" alt="Original Fig. 4.17, validation curves for compact GELU SimpleViT L. All curves dip after the first epoch and then recover." width="380"></a> |

*Each color identifies a fixed pruning percentage. Vertical values track validation accuracy over retraining epochs. Dashed lines show unpruned baselines.*

### Did physical compression reduce inference cost?

I timed a single CUDA forward pass for each compressed model relative to its own unpruned baseline. These relative measurements cannot tell us which activation had lower absolute latency.

| FFN pruned | Fewer parameters | Rational acceleration | GELU acceleration |
| ---: | ---: | ---: | ---: |
| 85% | 41.88% | 48.72% | 23.13% |
| 92% | 45.35% | 54.65% | 26.06% |
| 96% | 47.33% | 55.65% | 26.51% |
| 98% | 48.32% | 56.49% | 27.08% |

[Table 4.5, selected settings](results/table-4-5.csv) · At 98% FFN pruning, the model had 48.32% fewer parameters. Training, pruning and recovery together took nearly three times as long as training the dense model alone (p. 51).

### Did training again after compression always help?

Finally, I compared the compact GELU models [with and without further training](results/table-4-6.csv). At 92% pruning, retraining improved validation accuracy from 75.8% to 76.3%. At 96%, accuracy fell from 78.1% without retraining to 76.2% with it.

## What remained open?

On Imagenette, the compact models came close to or exceeded their original validation accuracy. With one seed and extra training, I could not isolate the effect of pruning. Most of the remaining parameters were in attention. Could I apply the same idea there?

> **Later review of the 2023 implementation**
>
> A later code review identified two concerns. Independent row and column selections could reconnect different neurons. PyTorch could also overwrite a reset applied to a temporary masked weight at the next forward pass. Whether the original initialization yielded a winning ticket remains open.

## CPU example

The [compact PyTorch example](src/model.py) is a later adaptation. The [tests](tests/test_activations.py) check forward passes and gradients on synthetic images and recompute the validation margins from Table 4.2.

Python 3.10+ · CPU · [PyTorch](requirements.txt)

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

---

The follow-up, *Lottery Tickets as Dense Networks*, extends this work to attention pruning and tests whether packing preserves predictions.
