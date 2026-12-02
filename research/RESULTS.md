# PRISM Results & Evaluation

This page records the current Model C held-out evaluation and the earlier Model A/B evidence. The numbers below are taken from preserved evaluation summaries; they should always be read with their dataset and protocol.

## Model C — latest held-out evaluation

| Metric | CIFAKE | GenImage |
|---|---:|---:|
| Images | 20,000 | 4,800 |
| Accuracy | **95.84%** | **72.17%** |
| Precision | 95.35% | 78.88% |
| Recall (AI class) | 96.39% | 60.54% |
| F1 score | 95.87% | 68.51% |

### Confusion matrices

Rows are actual classes `[REAL, AI]`; columns are predicted classes `[REAL, AI]`.

**CIFAKE**
```text
                 Pred REAL   Pred AI
Actual REAL         9,530       470
Actual AI              361     9,639
```

**GenImage**
```text
                 Pred REAL   Pred AI
Actual REAL         2,011       389
Actual AI              947     1,453
```

On GenImage, 947 of 2,400 AI images were classified as real (39.46% of the AI class). This is a major limitation and a central reason to continue investigating cross-generator generalisation.

### Interpretation

- Model C performs strongly on the CIFAKE held-out test set.
- Performance drops on the separate GenImage test set.
- The recall drop indicates that many AI-generated GenImage images are missed at the 0.5 decision threshold.
- The result supports further research into dataset shift and generator generalisation; it does not by itself identify the cause of the gap.

## Model B — CIFAKE official test

The preserved `augmentation_jpeg/official_test_results.json` reports:

| Metric | Result |
|---|---:|
| Images | 20,000 |
| Accuracy | 95.605% |
| Precision | 96.0424% |
| Recall | 95.13% |
| F1 score | 95.584% |
| Test loss | 0.1137006 |

Confusion matrix, rows actual `[REAL, AI]`, columns predicted `[REAL, AI]`:

```text
                 Pred REAL   Pred AI
Actual REAL         9,608       392
Actual AI              487     9,513
```

## Model A/B — exploratory GenImage comparison

The preserved comparison contains 400 images: 200 AI-generated and 200 real, with 50 of each class across eight generator groups.

| Metric | Model A | Model B |
|---|---:|---:|
| Accuracy | 49.25% | 52.75% |
| Precision | 49.60% | 51.68% |
| AI recall | 92.50% | 84.50% |
| F1 score | 64.57% | 64.14% |

This is a small exploratory sample. It should not be compared as if it were the same test set as Model C's 4,800-image GenImage evaluation.

## Model B — preprocessing robustness sample

The preserved file contains 1,600 rows: 400 images per condition (original, JPEG quality 95, JPEG quality 75, and PNG). The summary reports 52.75% accuracy for original, 52.5% for JPEG quality 95, and the same reported metrics for JPEG quality 75 and PNG as the original condition.

On this sample, encoding changes made little difference to the overall outcome. This is not a general proof about compression robustness.

## Evidence and artifacts

The Drive archive currently identifies:
- Model A/B per-image predictions and comparison summary.
- Model B per-image preprocessing predictions and summary.
- Model A/B contact sheets, including stratified contact sheets.
- Model C final evaluation JSON and per-image CIFAKE/GenImage predictions.
- Model C false-negative CSV and training history.
- Model C best and recovery checkpoints.

See [ARTIFACTS.md](ARTIFACTS.md) for the planned repository locations and handling policy.

## Reporting limitations

1. The datasets are different across the historical experiments; do not imply a controlled head-to-head comparison where none exists.
2. Model C generator-level metrics are not published here because the prediction-to-manifest row alignment still needs verification.
3. The 0.5 threshold is the reported evaluation threshold, not a universally optimal operating point.
4. Benchmark performance is not proof of real-world reliability or provenance.
