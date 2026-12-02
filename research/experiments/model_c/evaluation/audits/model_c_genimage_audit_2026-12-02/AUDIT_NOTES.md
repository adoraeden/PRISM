# PRISM — Model C GenImage Evaluation Audit

Audit date: 2026-12-02

## Purpose

This record associates the saved Model C GenImage predictions
with generator metadata from the GenImage test manifest.

## Source files

- Manifest: /content/drive/MyDrive/PRISM-results/model_c_combined_dataset/manifests/genimage_test.csv
- Predictions: /content/drive/MyDrive/PRISM-results/model_c_colab_rerun/evaluation/genimage_predictions.csv
- Final evaluation report: /content/drive/MyDrive/PRISM-results/model_c_colab_rerun/evaluation/model_c_final_evaluation.json

## Dataset checks

- Manifest rows: 4800
- Prediction rows: 4800
- Unique manifest image paths: 4800
- Row-by-row label equality: PASS
- Generator groups: 8

## Recorded overall evaluation

- Images: 4800
- Accuracy: 0.721667
- Precision: 0.788817
- Recall: 0.605417
- F1-score: 0.685054

## Inference ordering evidence

The recovered evaluation script:

1. Loads the manifest into a pandas DataFrame.
2. Constructs indexed cached image paths using manifest row indices.
3. Loads labels from the manifest in row order.
4. Uses a DataLoader with shuffle=False.
5. Appends labels and probabilities in batch order.
6. Saves predictions without an explicit sorting operation.

## Important limitation

The original temporary cache directory was not available during
this audit. The original cache-population process has not yet
been verified.

Therefore, although the evaluation code preserves the order
of its dataset, the correspondence between each indexed cached
image and its original manifest image has not been independently
established.

The row-by-row label equality check does not prove image-level
alignment.

Consequently, generator-level metrics in this audit are
PROVISIONAL and must not be presented as fully verified
per-generator performance.

## Interpretation boundary

The overall GenImage metrics are recorded from the original
evaluation report. This evaluation represents the specific
4,800-image sample and does not establish performance on all
image generators or real-world deepfakes.

## Files produced

- genimage_predictions_with_metadata_audit.csv
- genimage_generator_metrics_audit.csv
- source_checksums.json
- AUDIT_NOTES.md

## Follow-up: Rebuilt cache mapping (2026-12-02)

A temporary GenImage test cache was rebuilt from the original 4,800-image
evaluation manifest. The accompanying
`cache_rebuild_manifest_2026-12-02.csv` records the relationship between
each manifest row, its original Drive image path, and its newly rebuilt
temporary cache path. It also records the label, generator name, and
file size.

Integrity checks on this mapping confirmed:

- 4,800 rows.
- 4,800 unique original image paths.
- 4,800 unique rebuilt cache paths.
- 600 images for each of the eight generator groups.
- All expected mapping columns are present.

**Scope limitation:** This mapping documents a newly rebuilt cache. It
does not establish which exact cached files were consumed by the original
GenImage evaluation run, because the original temporary cache and its
row-to-file mapping were not preserved. Therefore, this follow-up does
not retroactively verify prediction-to-source-image alignment or validate
the provisional per-generator metrics from that earlier run.

No model retraining or new evaluation was performed as part of this
cache-rebuild follow-up.
