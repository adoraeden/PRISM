# PRISM
### Machine Learning & Synthetic Media Research

PRISM is the research direction of this repository: a practical exploration of machine learning, visual representations, synthetic-media detection, and how well learned patterns generalise beyond the data used to train a model.

This repository grew out of **TruthLens**, the original multimodal synthetic-media screening application. TruthLens remains part of the project as its application and baseline system; PRISM builds on that foundation through independent experiments and evaluation.

## Explore the project

| Area | What you'll find |
|---|---|
| [Research](research/) | Independent experiments, archived model evaluations, datasets, figures, notebooks, and research notes |
| [Original application — TruthLens](TruthLens/) | The original frontend, backend, pretrained detector integrations, tests, and application documentation |

## Current research direction

The independent research programme includes a from-scratch convolutional neural network (CNN) experiment on CIFAKE.

**Research question:** Does a CNN trained on CIFAKE learn indicators that generalise to images from unseen generators, or does it rely on dataset-specific patterns?

The experiment is kept separate from TruthLens' pretrained image detector. Its implementation and training instructions are documented in [the CIFAKE CNN experiment](research/experiments/cifake_cnn/README.md).

Earlier Model A, Model B, and Model C work is retained as research evidence. Start with the [research index](research/README.md) for the experiment archive and its evaluation caveats.

## Project progression

1. **TruthLens:** integrated pretrained image and audio models into a multimodal application, with a video analysis pipeline and supporting forensic diagnostics.
2. **PRISM:** use that application as a baseline, then investigate model behaviour through independent training, controlled evaluation, and generalisation experiments.

Results are reported with their dataset and evaluation limitations. Performance on one benchmark is not presented as proof of reliable real-world synthetic-media detection.

## Repository layout

```text
.
├── README.md
├── research/
│   ├── experiments/
│   │   ├── cifake_cnn/                 # From-scratch CIFAKE CNN experiment
│   │   ├── model_a_b/                  # Archived comparative experiment
│   │   ├── model_b/                    # Archived CIFAKE and preprocessing evaluations
│   │   └── model_c/                    # Training, evaluation, and audit records
│   ├── figures/
│   │   └── model_a_b/                  # Archived comparison figures
│   ├── notebooks/                      # Research notebooks
│   ├── archive_manifest.json           # Archived-file size and SHA-256 inventory
│   ├── dataset-metadata.json
│   └── requirements-research.txt
├── TruthLens/
│   ├── frontend/
│   ├── src/
│   ├── tests/
│   ├── evaluation/
│   ├── reports/
│   └── ...
└── .github/
```

## Getting started

- To understand the research organisation and archived results, start with [research/README.md](research/README.md).
- To run or extend the from-scratch CNN experiment, read the [CIFAKE CNN experiment notes](research/experiments/cifake_cnn/README.md).
- To explore the original application, start with [TruthLens/README.md](TruthLens/README.md).

PRISM is an evolving research project. New experiments and conclusions will be added as they are implemented and evaluated.
