# PRISM Research

Welcome to the research side of PRISM. This is where model experiments, evaluation evidence, and lessons from failures are organised.

## Start here

1. [Experiment timeline](EXPERIMENTS.md) — what Model A, Model B, and Model C investigated.
2. [Latest results](RESULTS.md) — the current held-out evaluation and what it tells us.
3. [Artifact guide](ARTIFACTS.md) — where checkpoints, logs, predictions, notebooks, and figures belong.
4. [CIFAKE CNN implementation](experiments/cifake_cnn/) — the original reproducible from-scratch CNN code.

## Research questions

- Can a custom CNN learn useful differences between real and AI-generated images?
- Does performance on CIFAKE transfer to images from other generators?
- Which kinds of generated images are most often missed?
- How do training choices such as JPEG augmentation affect robustness?
- What architectural changes are justified by the observed failure patterns?

## Research workflow

```text
Question → Dataset & protocol → Experiment → Held-out evaluation
        → Error analysis → Document findings → Next justified experiment
```

Every experiment should state its question, dataset, split, model/configuration, metrics, and limitations. Preserve failed runs and checkpoints when they provide useful evidence; never silently replace an earlier result with a newer one.

## Data policy

Datasets are not stored in Git. Keep source information, licences, dataset versions, split manifests, and checksums where possible. Do not commit private data, credentials, or local machine paths.

## Environment

See [requirements-research.txt](requirements-research.txt) for the research dependencies. The existing CIFAKE experiment setup is documented in [its experiment README](experiments/cifake_cnn/README.md).
