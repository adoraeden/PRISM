# PRISM

**Independent research into AI-generated image detection using custom deep-learning models.**

<p align="left">
  <img src="https://img.shields.io/badge/PyTorch-2.14%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Focus-Computer%20Vision-5865F2" alt="Computer vision" />
  <img src="https://img.shields.io/badge/Research-Experimental-8A63D2" alt="Experimental research" />
</p>

PRISM is a machine-learning research project investigating whether custom neural networks can distinguish genuine images from AI-generated images—and, more importantly, how well that behaviour generalises beyond the dataset used for training.

The work includes model development from random initialisation, controlled training, benchmark evaluation, cross-generator testing, and error analysis.

PRISM is connected to **[TruthLens](TruthLens/)**, the synthetic-media analysis application. TruthLens is the application; PRISM is the independent model-research programme. The research models described here are not presented as production-ready detectors.

---

## Research results

The central question is not simply whether a model can score highly on a familiar benchmark. It is whether the patterns it learns remain useful when it encounters images from different sources and generators.

### Model C — custom CNN

Model C is the main from-scratch CNN experiment. It was trained on CIFAKE and evaluated on the official CIFAKE test set, with a separate cross-dataset evaluation recorded for GenImage.

| Metric | CIFAKE official test | GenImage sample |
|---|---:|---:|
| Images | 20,000 | 4,800 |
| Accuracy | **95.84%** | **72.17%*** |
| Precision | 95.35% | 78.88%* |
| AI recall | 96.39% | 60.54%* |
| F1 score | 95.87% | 68.51%* |

* **GenImage figures are archived report values and should be treated as provisional.** The original evaluation's temporary image cache and prediction-to-source mapping were not preserved, so the audit could not independently verify the correspondence between every prediction and its original image. A later cache rebuild verified a new mapping of 4,800 unique source paths and 4,800 unique cache paths (600 per generator), but it does not establish which files the original evaluation consumed. No new evaluation was performed during that audit. See the [Model C GenImage audit notes](research/experiments/model_c/evaluation/audits/model_c_genimage_audit_2026-12-02/AUDIT_NOTES.md) and [research index](research/README.md).

The archived GenImage sample was balanced: 2,400 AI-generated images and 2,400 real images. Its recorded confusion matrix is also subject to the evaluation-alignment caveat above.

### Earlier experiments

| Experiment | Evaluation set | Accuracy | Interpretation |
|---|---|---:|---|
| Model A | GenImage exploratory sample (400 images) | 49.25% | Early custom-CNN baseline |
| Model B | GenImage exploratory sample (400 images) | 52.75% | JPEG-augmentation experiment |
| Model B | CIFAKE official test (20,000 images) | 95.605% | Separate held-out benchmark result |
| Model C | CIFAKE official test (20,000 images) | **95.84%** | Main from-scratch CNN result |
| Model C | GenImage sample (4,800 images) | 72.17%* | Archived cross-generator result; provisional |

The Model A/B GenImage sample and Model C GenImage evaluation use different samples. They are not a controlled head-to-head comparison. The Model B preprocessing experiment also examined 400 images under each of four conditions (original, JPEG quality 95, JPEG quality 75, and PNG); it is exploratory evidence, not proof of general compression robustness.

**What the results tell us:** high performance on CIFAKE does not automatically transfer to a different image collection. The gap between the CIFAKE result and the archived GenImage result is a reason to investigate generalisation, dataset bias, and evaluation quality—not a claim that the model can reliably identify image origins in the real world.

---

## Model C — architecture and training

Model C is a custom convolutional neural network trained from random initialisation. It does not use a pretrained image backbone.

| Property | Configuration |
|---|---|
| Architecture | Five-stage custom CNN |
| Trainable parameters | 889,633 |
| Input | 64 × 64 RGB |
| Output | One binary-classification logit |
| Label mapping | `REAL = 0`, `AI-generated = 1` |
| Framework | PyTorch |
| Optimizer | AdamW |
| Loss | BCEWithLogitsLoss |
| Batch size | 64 |
| Maximum epochs | 20 |
| Random seed | 42 |
| Training hardware | Google Colab NVIDIA T4 |
| Selected checkpoint | Epoch 6 (selected by validation loss) |
| Early stopping | Epoch 11 |

The network uses five convolutional stages with channel widths of 32, 64, 96, 128, and 160. Each stage contains two convolution layers with batch normalisation and ReLU activation. Adaptive average pooling feeds a small fully connected classification head.

### Training and evaluation separation

- CIFAKE contains 120,000 images: 50,000 real and 50,000 AI-generated training images, plus 10,000 of each class in the official test set.
- The training directory was split reproducibly into 90,000 training images and 10,000 validation images (seed 42).
- The official 20,000-image test set was kept separate from training and validation.
- The best checkpoint was selected using validation loss.
- The positive class is explicitly mapped to AI-generated (`1`); genuine images are mapped to `0`.

### CIFAKE confusion matrix

Rows are actual labels; columns are predicted labels.

|  | Predicted REAL | Predicted AI |
|---|---:|---:|
| Actual REAL | 9,530 | 470 |
| Actual AI | 361 | 9,639 |

### GenImage evaluation scope

The archived sample contains 4,800 images, balanced between real and AI-generated images, across eight generator groups: ADM, BigGAN, GLIDE, Midjourney, Stable Diffusion 1.4, Stable Diffusion 1.5, VQDM, and Wukong.

The archived overall report records this matrix:

|  | Predicted REAL | Predicted AI |
|---|---:|---:|
| Actual REAL | 2,011 | 389 |
| Actual AI | 947 | 1,453 |

**This matrix inherits the provisional status of the original GenImage evaluation.** It should not be used to make generator-level claims until prediction-to-source alignment is independently established.

---

## Experiment progression

- **Model A:** early custom-CNN baseline and a small GenImage exploratory comparison.
- **Model B:** JPEG-augmentation experiment, CIFAKE evaluation, and preprocessing-condition checks.
- **Model C:** larger from-scratch CNN training run, followed by CIFAKE and GenImage evaluation.
- **PRISM-Net:** a planned next architecture. It has not yet been trained or evaluated.

The [research index](research/README.md) links to archived experiment outputs, evaluation evidence, figures, notebooks, dataset metadata, and the Model C audit. Archived files are evidence of recorded experiments; not every archived result has necessarily been independently reproduced.

---

## Repository structure

```text
PRISM/
├── research/
│   ├── experiments/
│   │   ├── cifake_cnn/       # Current from-scratch CNN experiment
│   │   ├── model_a_b/        # Archived exploratory comparisons
│   │   ├── model_b/          # CIFAKE and preprocessing evaluations
│   │   └── model_c/          # Training, evaluation, and audit records
│   ├── figures/              # Research figures
│   ├── notebooks/            # Research notebooks
│   ├── data/                 # Local datasets (not committed)
│   ├── README.md              # Research archive index
│   └── requirements-research.txt
├── TruthLens/                 # Synthetic-media analysis application
└── .github/                   # Repository automation
```

Raw CIFAKE and GenImage datasets are not stored in this repository. They remain in their source locations or local research-data directories. Model checkpoints and larger generated artifacts are kept separately from ordinary source-code history.

---

## Reproducing the research

Start with the [CIFAKE CNN experiment guide](research/experiments/cifake_cnn/README.md). It documents the dataset layout, label mapping, training configuration, model architecture, command-line options, output files, and tests.

The experiment expects CIFAKE under `research/data/kaggle_image/`, with `train/` and `test/` subdirectories. Dataset files and generated checkpoints are not intended to be committed to the repository.

For the archived experiments and their interpretation, see the [research index](research/README.md).

---

## Limitations and responsible interpretation

- Benchmark accuracy is evidence about the tested dataset and conditions, not proof of real-world reliability.
- Strong CIFAKE performance does not establish performance on unseen generators or future image-generation systems.
- The archived Model C GenImage results have a documented prediction-to-source alignment limitation; treat them as provisional.
- The Model A/B and Model C GenImage evaluations use different samples and should not be compared as if they were one controlled experiment.
- A model prediction cannot prove an image's origin, authenticity, or intent.
- PRISM is experimental research and should not be used as the sole basis for high-stakes decisions.

## Project areas

- **Research:** [Research archive and experiment index](research/README.md)
- **Application:** [TruthLens](TruthLens/) and its [setup documentation](TruthLens/README.md)

---

*PRISM is an evolving research project. Results and conclusions will be updated as experiments are reproduced, audited, and extended.*
