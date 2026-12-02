# PRISM
### **Synthetic Media Research, Built on Evidence**

<p align="center">
  <strong>Learning what AI-generated images look like — and, more importantly, where detectors fail.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Research-Computer%20Vision-6C63FF?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Active%20Research-16A34A?style=for-the-badge" />
</p>

PRISM is an independent machine-learning research project exploring how neural networks distinguish real images from AI-generated images, how well those patterns transfer to unfamiliar generators, and why models make mistakes.

It grew out of **[TruthLens](TruthLens/)**, a multimodal synthetic-media analysis application. TruthLens is the application; PRISM is the research programme developing and evaluating custom detection models.

---

## At a glance

| Research snapshot | Result |
|---|---:|
| Model C — CIFAKE test accuracy | **95.84%** |
| Model C — GenImage test accuracy | **72.17%** |
| CIFAKE test images | 20,000 |
| GenImage test images | 4,800 |
| Model C trainable parameters | 889,633 |
| Model C training | From random initialisation |

> **The important finding:** strong performance on CIFAKE did not transfer equally well to GenImage. This gap is a central research problem, not something to hide behind one headline accuracy number.

## Latest evaluation

These figures are from the preserved **Model C Colab rerun** evaluation artifacts.

| Metric | CIFAKE held-out test | GenImage held-out test |
|---|---:|---:|
| Images | 20,000 | 4,800 |
| Accuracy | **95.84%** | **72.17%** |
| Precision | 95.35% | 78.88% |
| Recall (AI class) | 96.39% | 60.54% |
| F1 score | 95.87% | 68.51% |

GenImage evaluation included 2,400 AI-generated and 2,400 real images. At the 0.5 decision threshold, the model missed 947 of the 2,400 AI-generated images. See the [full evaluation notes](research/RESULTS.md) for the confusion matrices and interpretation.

**These are benchmark results, not a claim of reliable real-world detection.** Dataset composition, generator coverage, image processing, and evaluation design all affect performance.

---

## Explore PRISM

| Start here | What it contains |
|---|---|
| [Research overview](research/README.md) | How the research is organised |
| [Experiment timeline](research/EXPERIMENTS.md) | Model A → Model B → Model C and what each investigated |
| [Latest results](research/RESULTS.md) | Evaluation metrics, failure analysis, and limitations |
| [Research artifacts](research/ARTIFACTS.md) | Checkpoints, logs, notebooks, plots, and reproducibility records |
| [CIFAKE CNN experiment](research/experiments/cifake_cnn/) | The original reproducible from-scratch CNN implementation |
| [TruthLens application](TruthLens/README.md) | The application built around synthetic-media analysis |

## Research journey

```text
TRUTHLENS
   │  Application and initial detector investigations
   ▼
MODEL A
   │  Early custom-CNN baseline and initial GenImage probe
   ▼
MODEL B
   │  JPEG-augmentation experiment and preprocessing robustness checks
   ▼
MODEL C
   │  Custom CNN trained from scratch; larger held-out evaluation
   ▼
PRISM-NET
      Next research stage: a carefully evaluated custom architecture
```

The sequence records the research progression. It does not imply that every experiment is directly comparable: Model A/B and Model C used different evaluation sets and protocols. See the [experiment timeline](research/EXPERIMENTS.md).

## What makes this a research project?

- **From-scratch learning:** custom CNN weights are learned from random initialisation rather than imported from a pretrained image backbone.
- **Held-out evaluation:** training, validation, and test data are kept separate.
- **Cross-generator testing:** performance is examined beyond CIFAKE using GenImage.
- **Failure analysis:** false negatives, per-image predictions, model disagreements, and contact sheets are retained for inspection.
- **Honest reporting:** weak generalisation and uncertainty are documented alongside strong benchmark scores.

## Repository map

```text
PRISM/
├── research/
│   ├── experiments/          # Model implementations and experiment code
│   ├── reports/               # Research findings and evaluation notes
│   ├── figures/               # Charts and visual analysis
│   ├── manifests/             # Dataset and evaluation manifests
│   ├── RESULTS.md
│   ├── EXPERIMENTS.md
│   └── ARTIFACTS.md
├── TruthLens/                 # Existing multimodal application
└── .github/                   # Automated checks
```

## Reproducibility and data

Research code, configurations, lightweight logs, metrics, and documentation belong in Git. Large datasets are not copied into the repository. Large checkpoints and generated artifacts are tracked through a documented release/artifact process so the Git history remains manageable.

Start with [research/README.md](research/README.md) for the research environment and dataset setup.

## Current limitations

- CIFAKE performance does not predict performance on unseen image generators.
- Model C's GenImage accuracy and AI recall show a substantial generalisation gap.
- Generator-level Model C conclusions require verified alignment between prediction rows and source-image metadata before being published.
- A model score is not proof that an image is AI-generated, authentic, deceptive, or malicious.
- The current work is experimental and should not be used as a sole basis for high-stakes decisions.

---

<p align="center">
  <strong>PRISM — investigate the signal. Measure the gap. Learn from the failures.</strong>
</p>
