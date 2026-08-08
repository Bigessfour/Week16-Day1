# MNIST Challenge Findings

Day 1 challenge: architecture and hyperparameter experiments on MNIST.

All runs used the full MNIST train/test split, batch size 64, Adam optimizer, and the baseline settings unless noted.

## Architecture experiments

Fixed hyperparameters: learning rate `0.001`, `3` epochs.

| Configuration          | Hidden layers | Test accuracy | Train time (s) | Notes                      |
| ---------------------- | ------------- | ------------: | -------------: | -------------------------- |
| Baseline (lab default) | 128, 64       |        97.34% |           4.97 | Two hidden layers          |
| Removed layer          | 128           |        96.41% |           4.82 | One hidden layer           |
| Added layer            | 128, 64, 32   |        96.54% |           4.97 | Three hidden layers        |
| Wider layers           | 256, 128      |        97.62% |           5.37 | More neurons per layer     |
| Narrow layers          | 64, 32        |        96.82% |           4.65 | Fewer neurons per layer    |
| Single wide layer      | 256           |        97.65% |           5.08 | One layer with 256 neurons |
| Single narrow layer    | 32            |        95.91% |           4.55 | One layer with 32 neurons  |

## Hyperparameter experiments

Fixed architecture unless noted: hidden layers `[128, 64]`.

### Learning rate (3 epochs)

| Learning rate | Test accuracy | Train time (s) |
| ------------- | ------------: | -------------: |
| 0.01          |        95.46% |           5.48 |
| 0.001         |        97.04% |           5.17 |
| 0.0001        |        94.20% |           5.05 |

### Epoch count (learning rate 0.001)

| Epochs | Test accuracy | Train time (s) |
| ------ | ------------: | -------------: |
| 1      |        95.30% |           1.66 |
| 3      |        97.01% |           4.91 |
| 5      |        97.48% |           7.87 |
| 10     |        97.79% |          16.56 |

## Comparison summary

**Best accuracy:** `epochs_10` — baseline architecture `[128, 64]`, learning rate `0.001`, `10` epochs — **97.79%** in 16.56s.

**Fastest training:** `epochs_1` — same architecture and learning rate, `1` epoch — **1.66s**, **95.30%** accuracy.

**Best architecture-only result:** `single_layer_256` — **97.65%** with one hidden layer of 256 neurons (still using 3 epochs and lr 0.001).

## Patterns observed

1. **Capacity matters, but not always.** Wider networks (256 neurons) outperformed very narrow ones (32 neurons). The 32-neuron model dropped to 95.91%.
2. **Depth alone did not help here.** Adding a third hidden layer (128 → 64 → 32) scored lower than the lab baseline. Removing a layer also hurt accuracy.
3. **Learning rate 0.001 was the sweet spot.** `0.01` was too aggressive and `0.0001` learned too slowly for only 3 epochs.
4. **More epochs improved accuracy with diminishing returns.** Accuracy climbed from 95.30% at 1 epoch to 97.79% at 10 epochs, but training time grew roughly linearly.
5. **Speed vs. accuracy trade-off.** One epoch was about 10x faster than ten epochs, but lost 2.5 percentage points of accuracy.

## Bonus analysis

Using the best model (`best_mnist_model.pth`):

### Five sample test images

| Index | True label | Predicted | Confidence |
| ----: | ---------: | --------: | ---------: |
|     0 |          7 |         7 |       100% |
|    17 |          7 |         7 |       100% |
|    42 |          4 |         4 |       100% |
|    99 |          9 |         9 |       100% |
|   123 |          6 |         6 |       100% |

These five samples were all correct with very high confidence after 10 epochs of training.

### High-confidence mistake

- **Test index 445:** true label **6**, predicted **0**, confidence **100%**
- This is a useful example of the model being wrong while still extremely confident.

## Deliverables

- Notebook section: `mnist_classifier.ipynb` (Challenge section)
- Best model: `best_mnist_model.pth`
- Raw results: `experiment_results.json`
