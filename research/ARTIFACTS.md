# Research Artifact Guide

This page explains what is preserved and how each artifact should be stored. The aim is a useful, navigable research record—not a repository full of unexplained files.

## Artifact categories

| Artifact | Recommended location | Git policy |
|---|---|---|
| Training and evaluation source code | `research/experiments/<experiment>/` | Commit |
| Small configuration JSON and run metadata | `research/experiments/<experiment>/configs/` | Commit after removing local paths/secrets |
| Training history CSV | `research/experiments/<experiment>/logs/` | Commit |
| Evaluation summaries and metrics | `research/experiments/<experiment>/results/` | Commit |
| Per-image predictions | `research/experiments/<experiment>/predictions/` | Commit if reasonably sized and contains no private data |
| Contact sheets and charts | `research/figures/` | Commit selected, useful images |
| Dataset manifests and source metadata | `research/manifests/` | Commit after path sanitisation |
| Dataset archives and raw images | External dataset source / documented storage | Do not commit |
| Model checkpoints | GitHub Release or suitable artifact storage | Avoid ordinary Git history |
| Colab notebooks | `research/notebooks/` | Commit cleaned, reproducible notebooks |

## Current Drive archive map

The following folders were identified in the research Drive inventory:

- `PRISM-results/augmentation_jpeg/`
- `PRISM-results/genimage_model_comparison/`
- `PRISM-results/preprocessing_robustness_model_b/`
- `PRISM-results/genimage_failure_contact_sheets/`
- `PRISM-results/genimage_stratified_contact_sheets/`
- `PRISM-results/model_c_colab_rerun/`
- `PRISM-results/model_c_combined_dataset/`
- `PRISM-results/model_c_genimage/`
- `TruthLens-ML-Experiments/checkpoints/`
- `TruthLens-ML-Experiments/datasets/`
- `TruthLens-ML-Experiments/reports/`
- `TruthLens-ML-Experiments/training-logs/`

The Colab notebook folder includes the original TruthLens first-model training notebook and a copy. Duplicate notebooks should be compared before one is selected as canonical; do not delete either during archival.

## Model C checkpoint handling

The Drive archive includes:
- `best_model.pt`
- `latest_checkpoint.pt`
- `college_safety_backup.pt`
- `pre_restart_backup.pt`
- `recovery_backup_batch500.pt`

Preserve all five until their run metadata and purpose have been documented. The best checkpoint is the selected evaluation model; recovery checkpoints are historical recovery evidence, not additional final models. Store the files in a release/artifact bundle with a manifest containing filename, size, SHA-256, associated run, and intended use.

## Dataset handling

Do not commit the CIFAKE or GenImage image archives. Keep dataset source, licence, version, split definitions, class mapping, generator labels, and checksums in metadata/manifests. Remove Colab absolute paths such as `/content/drive/MyDrive/...` before committing manifests.

## Notebook handling

Keep notebooks that explain meaningful experiments. Before committing:
- remove output cells containing personal paths, tokens, or private data;
- remove redundant duplicate notebooks only after comparison;
- preserve execution order and document required dataset locations;
- avoid committing giant embedded datasets or checkpoint blobs.

## Integrity

For every external artifact bundle, generate a SHA-256 manifest. Never silently replace a checkpoint or evaluation file; record the source run and commit a new version.
