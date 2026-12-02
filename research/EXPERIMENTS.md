# PRISM Experiment Timeline

This page gives a plain-language map of the experiments preserved in the research archive. Details are added only where the source artifacts support them.

## Model A — early custom-CNN baseline

**Purpose:** establish an early custom-model baseline and examine behaviour on a small GenImage sample.

The preserved 400-image comparison file contains 50 AI-generated and 50 real images for each of eight generator groups. The sample is useful for exploratory comparison, but it is too small to establish broad generalisation.

## Model B — JPEG augmentation and preprocessing checks

**Purpose:** investigate a custom CNN trained with JPEG augmentation and check how the same small GenImage sample behaves under different image encodings.

Preserved evidence includes:
- CIFAKE official test metrics and confusion matrix.
- Per-image predictions for the 400-image GenImage comparison.
- A 1,600-row preprocessing robustness file covering original, JPEG quality 95, JPEG quality 75, and PNG conditions.
- A summary JSON for those conditions.

The observed preprocessing differences on this sample were small. This does not prove JPEG augmentation is ineffective in general.

## Model C — larger from-scratch experiment

**Purpose:** evaluate a custom CNN trained from random initialisation on CIFAKE, then measure how its performance transfers to a separate GenImage test set.

Preserved run artifacts include the training script, run configuration, training history, best and recovery checkpoints, CIFAKE predictions, GenImage predictions, final metrics, and false-negative analysis.

### Model C evaluation snapshot

| Dataset | Images | Accuracy | AI recall |
|---|---:|---:|---:|
| CIFAKE held-out test | 20,000 | 95.84% | 96.39% |
| GenImage held-out test | 4,800 | 72.17% | 60.54% |

The GenImage result shows that high CIFAKE accuracy does not guarantee strong cross-generator performance. The [results page](RESULTS.md) explains the confusion matrices and limitations.

## Comparability warning

Do not treat the Model A/B 400-image GenImage comparison as directly interchangeable with Model C's 4,800-image GenImage evaluation. They are different evaluation samples and must be reported separately. Generator-specific Model C metrics should not be published until prediction order has been verified against the image manifest.

## Next research stage — PRISM-Net

PRISM-Net is the planned next custom architecture research stage, not a claim that a new model has already been trained or evaluated. Its design should be motivated by Model C's measured failure patterns and evaluated with a controlled protocol.
