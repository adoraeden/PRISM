# PRISM Research

This directory contains independent machine-learning experiments and their research-specific resources. It keeps experiment code, evaluation evidence, datasets metadata, figures, and notebooks separate from the original TruthLens application.

## Current experiment

- [CIFAKE CNN](experiments/cifake_cnn/README.md): a convolutional neural network trained from random initialisation to study image features and cross-generator generalisation.
- [Dataset metadata](dataset-metadata.json): source metadata for CIFAKE.
- [Research environment requirements](requirements-research.txt): dependencies for the research environment.

The CIFAKE dataset is not committed to Git because of its size. Place the downloaded dataset at `research/data/kaggle_image/`, with `train/` and `test/` subdirectories. The experiment's dataset loader expects that location.

## Archived experiments and evaluation evidence

The following directories preserve earlier experiment outputs and supporting records. They are archived evidence, not a statement that every result has been independently reproduced or fully validated.

| Experiment | Contents |
|---|---|
| [Model A/B — GenImage 400-image sample](experiments/model_a_b/genimage_400_sample/) | Comparative results and per-image predictions from an exploratory sample. These results should be interpreted within that sample's scope. |
| [Model B — CIFAKE official test](experiments/model_b/cifake_official_test/) | Saved evaluation results and training history for the CIFAKE official test set. |
| [Model B — preprocessing robustness](experiments/model_b/preprocessing_robustness/) | Saved per-image predictions and summary results for preprocessing tests. |
| [Model C — training](experiments/model_c/training/) | Training script, run information, and training history. |
| [Model C — evaluation](experiments/model_c/evaluation/) | Saved CIFAKE and GenImage predictions, evaluation report, and false-negative records. |
| [Model C — GenImage audit](experiments/model_c/evaluation/audits/model_c_genimage_audit_2026-12-02/) | Audit notes, source checksums, generator-level audit output, and the rebuilt cache mapping. |

Supporting material:

- [Model A/B figures](figures/model_a_b/): archived comparison contact sheets.
- [Research notebooks](notebooks/): archived training notebook.
- [Archive manifest](archive_manifest.json): file sizes and SHA-256 checksums for the archived files listed in the manifest.

### Model C GenImage interpretation caveat

The archived Model C GenImage evaluation contains 4,800 predictions and a recorded overall evaluation report. However, the original temporary image cache and its row-to-file mapping were not preserved. The audit therefore could not independently establish the correspondence between each prediction and its original source image.

A cache was subsequently rebuilt and its new mapping checked for 4,800 unique source paths, 4,800 unique cache paths, and 600 images per generator. This documents the rebuilt cache only; it does **not** prove which files were consumed by the original evaluation. The audit's generator-level metrics remain **provisional** and must not be presented as fully verified per-generator performance. No retraining or new evaluation was performed as part of that cache-rebuild follow-up.

See [the full Model C audit notes](experiments/model_c/evaluation/audits/model_c_genimage_audit_2026-12-02/AUDIT_NOTES.md) before interpreting those results.

## Research principle

Keep training, validation, and final evaluation distinct. Preserve source data and evaluation mappings wherever possible. Treat results as evidence about the tested dataset and conditions, not as a guarantee of real-world performance.
