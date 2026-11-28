# Robust and Lightweight Traffic Sign Recognition

**A comparative and ablation study of CNN and residual architectures**

Deep Learning course project on cropped traffic sign classification using the **German Traffic Sign Recognition Benchmark (GTSRB)**. This study investigates the relationship between classification accuracy, robustness to image degradation and computational efficiency by training six CNN configurations from scratch under a common experimental protocol.

## Team

| S. No. | Name | Roll number |
| --- | --- | --- |
| 1 | Harshita Deewan | 24DCS023 |
| 2 | Pearl | 24UCS205 |
| 3 | Vani | 24UCS073 |
| 4 | Anushka Jain | 24UCS267 |

## Table of contents

- [Abstract](#abstract)
- [Problem statement and motivation](#problem-statement-and-motivation)
- [Objectives and research questions](#objectives-and-research-questions)
- [Repository contents](#repository-contents)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Experimental methodology](#experimental-methodology)
- [Model architectures](#model-architectures)
- [Training configuration](#training-configuration)
- [Evaluation metrics](#evaluation-metrics)
- [Validation and model selection](#validation-and-model-selection)
- [Experimental results](#experimental-results)
- [Ablation studies](#ablation-studies)
- [Robustness analysis](#robustness-analysis)
- [Computational efficiency](#computational-efficiency)
- [Failure case analysis and explainability](#failure-case-analysis-and-explainability)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Notebook outputs and artifacts](#notebook-outputs-and-artifacts)
- [Contributions](#contributions)
- [Limitations and future work](#limitations-and-future-work)
- [Conclusion](#conclusion)
- [References](#references)

## Abstract

Traffic sign recognition is a multiclass image classification problem in which visual differences between categories may be subtle, especially when signs contain similar digits, shapes or symbols. In practical imaging conditions, noise, motion blur, low illumination, occlusion and reduced contrast can further degrade recognition performance. Increasing network complexity may improve representation learning, but it does not necessarily provide better generalization or efficient inference.

This project compares a plain convolutional neural network (CNN) with residual, squeeze-and-excitation (SE), and depthwise separable convolution variants. A sixth model is trained with additional synthetic image corruptions to study robustness. All architectures use the same track-aware training/validation split, input size, optimizer, learning-rate schedule and checkpoint selection criterion. The final model is selected using validation performance before independent testing.

In the recorded experiment, the plain CNN achieved **96.03% clean test accuracy and 94.02% macro F1**, the highest among the six models. Corruption-aware training increased mean corrupted-image accuracy from 75.49% to 79.89% relative to the matched residual parent. Depthwise separable convolution reduced trainable parameters by 83.08% and multiply-accumulate operations by 83.17%, although this came with a substantial performance penalty. These observations highlight the need to evaluate accuracy, robustness and efficiency independently rather than assuming that architectural complexity or compression automatically improves a classifier.

## Problem statement and motivation

Given an RGB image containing a cropped traffic sign, the task is to predict its category from 43 possible classes. The classifier must distinguish both visually dissimilar signs and closely related categories, such as different speed limits, directional signs and triangular warning signs.

The project addresses three practical challenges:

- **Recognition accuracy:** fine-grained visual differences and unequal class frequencies can lead to systematic misclassification.
- **Robustness:** degradation of image quality may obscure the visual features used for classification.
- **Efficiency:** the number of parameters and operations affects storage and computational cost, but a smaller network is not necessarily faster on every hardware platform.

The work is restricted to cropped-image classification. It does not perform traffic sign localization, object detection in complete road scenes, video tracking or driving decisions.

## Objectives and research questions

1. Implement a conventional CNN baseline and residual CNN variants from scratch.
2. Investigate the effect of identity shortcuts on classification performance while keeping the number of trainable parameters unchanged.
3. Evaluate whether SE channel attention improves recognition by reweighting feature channels.
4. Measure the accuracy and efficiency trade-off introduced by depthwise separable convolutions.
5. Investigate whether corruption-aware augmentation improves robustness compared with an otherwise identical residual model.
6. Compare clean and degraded-image performance using accuracy, macro precision, macro recall and macro F1.
7. Analyze failure cases through confusion matrices, class-wise recall, paired clean/corrupted examples and Grad-CAM.
8. Maintain a reproducible experiment through fixed seeds, explicit data splits, saved configurations, model checkpoints and exported metrics.

The central question is whether architectural improvements and specialized augmentation can provide a better balance of clean recognition, robustness and computational cost than the conventional baseline. The hypotheses are tested experimentally; improvements are not assumed in advance.

## Repository contents

```text
Traffic-Sign-Recognition/
├── Traffic_Sign_Recognition.ipynb
├── README.md
├── Traffic_Sign_Recognition_Report.pdf
└── Traffic_Sign_Recognition_PPT.pptx
```

| File | Description |
| --- | --- |
| [Traffic_Sign_Recognition.ipynb](Traffic_Sign_Recognition.ipynb) | Complete executed notebook with dataset preparation, model definitions, training, evaluation, plots and interpretations. |
| [README.md](README.md) | Project overview, methodology, detailed experimental results and reproduction instructions. |
| [Traffic_Sign_Recognition_Report.pdf](Traffic_Sign_Recognition_Report.pdf) | Five-page academic report covering the problem, method, results, failure cases and contributions. |
| [Traffic_Sign_Recognition_PPT.pptx](Traffic_Sign_Recognition_PPT.pptx) | Presentation slides for the project evaluation and discussion. |

The dataset, trained checkpoints and standalone result files are not required as additional repository uploads. The notebook downloads the dataset and generates the result directories and archive during execution. The submitted notebook retains the original experimental outputs for inspection without retraining.

## Dataset and preprocessing

### German Traffic Sign Recognition Benchmark (GTSRB)

GTSRB is a publicly available benchmark for traffic sign classification, consisting of real-world cropped RGB images categorized into 43 classes. The categories include speed limits, prohibitory signs, mandatory directions, priority signs and danger warnings. Images vary in size, illumination, background and visual quality.

- Dataset reference: [GTSRB benchmark](https://benchmark.ini.rub.de/gtsrb_dataset.html)
- Loader: [`torchvision.datasets.GTSRB`](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.GTSRB.html)
- Target: a single integer class ID between 0 and 42.
- Model input: a 32 × 32 RGB image.

The recorded loader returned **26,640 development images and 12,630 official test images**, covering all 43 categories. The commonly reported GTSRB training count is 39,209; the reason for the difference was not established in this experiment. All results in this README refer to the actual downloaded data, not the larger commonly cited training set.

### Exploratory data analysis

Before training, the notebook displays examples of every class, plots the development class distribution and examines original image dimensions. Class counts in the downloaded development pool range from 150 to 1,500, a 10:1 imbalance ratio. In a reproducible sample of 1,000 development images, widths range from 25 to 231 pixels and heights from 26 to 213 pixels.

This motivates a common input resolution and the use of macro-averaged metrics alongside overall accuracy. Resizing simplifies batching and limits computational cost but may discard small discriminative details.

### Track-aware data splitting

GTSRB development images include multiple frames of the same tracked traffic sign. Randomly assigning individual frames to training and validation could allow nearly identical images of the same sign to appear in both partitions. To reduce this leakage risk, the notebook extracts the track identifier from the original filename and combines it with the class ID. Validation tracks are sampled independently within each class; all frames belonging to a selected track remain together.

| Partition | Images | Tracks | Purpose |
| --- | ---: | ---: | --- |
| Training | 21,360 | 712 | Parameter optimization |
| Validation | 5,280 | 176 | Checkpoint and model selection |
| Official test | 12,630 | Not provided | Independent final evaluation |
| Total | 39,270 | — | Recorded dataset |

The development split is approximately 80.2% training and 19.8% validation by image count. All 43 classes occur in both development partitions. The notebook verifies that the number of shared training/validation tracks is zero and exports a manifest containing relative image paths, class labels, tracks and split assignments. The official test images are not used to fit the models or select the final architecture.

### Image preprocessing and loading

1. Load the development and official test archives using torchvision.
2. Read images in RGB format and resize them to 32 × 32 with bilinear interpolation.
3. Cache image tensors as unsigned 8-bit integers in channel-first format (3 × 32 × 32) to reduce memory use and repeated image decoding.
4. Convert each batch to floating point on the selected device and divide pixel intensities by 255 to obtain values in [0, 1].
5. Use integer class labels for multiclass cross-entropy loss.
6. Shuffle training batches using a seeded generator; preserve validation and test ordering.

All six models receive the same mild geometric training augmentation: rotation within approximately ±10° and normalized affine translations within ±0.12. Horizontal flipping is excluded because it can change the semantic meaning of directional signs. Clean validation and test inputs receive no random geometric augmentation.

## Experimental methodology

```mermaid
flowchart TD
    A[GTSRB dataset] --> B[Exploratory analysis and track-aware split]
    B --> C[Training and validation sets]
    B --> T[Independent official test set]
    C --> D[Train baseline and four residual variants]
    D --> E[Select best residual candidate by validation macro F1]
    E --> F[Train matching corruption-aware variant]
    F --> G[Select final model using validation-only score]
    G --> H[Evaluate all six trained configurations]
    T --> H
    H --> I[Clean metrics and ablation comparisons]
    H --> J[Corruption stress tests and efficiency measurements]
    H --> K[Failure analysis and Grad-CAM]
    I --> L[Export metrics, figures and checkpoints]
    J --> L
    K --> L
```

The experimental design keeps the data split, training budget, optimizer, geometric augmentation, input resolution and shared architecture components constant. Model variants differ in specific architectural components, allowing matched comparisons. The robust-training experiment changes only the additional corruption augmentation relative to its selected residual parent and starts training from scratch.

## Model architectures

### Shared network structure

A single configurable `TrafficCNN` class implements the architecture family. It accepts three Boolean options controlling residual shortcuts, SE attention and separable convolution. This avoids unrelated changes between models.

| Stage | Operation | Output shape (excluding batch) |
| --- | --- | --- |
| Input | RGB image | 3 × 32 × 32 |
| Stem | 3 × 3 convolution, batch normalization, ReLU | 24 × 32 × 32 |
| Feature stage 1 | Two convolution-BN operations, optional shortcut and attention | 24 × 32 × 32 |
| Downsampling 1 | 1 × 1 convolution, stride 2, BN, ReLU | 48 × 16 × 16 |
| Feature stage 2 | Configurable feature block | 48 × 16 × 16 |
| Downsampling 2 | 1 × 1 convolution, stride 2, BN, ReLU | 96 × 8 × 8 |
| Feature stage 3 | Configurable feature block | 96 × 8 × 8 |
| Pooling | Global average pooling | 96 × 1 × 1 |
| Classifier | Flatten and linear layer | 43 logits |

Batch normalization and ReLU are used throughout the shared network. Global average pooling reduces each final feature map to one value, avoiding a large fully connected head. The classifier outputs raw logits; softmax is applied only when probabilities are needed for prediction or inspection.

### M1 — Plain CNN (baseline)

The baseline uses standard convolutions in all feature blocks without residual shortcuts or attention. Each block applies two convolution-BN operations with ReLU after the first and after the final block output. Its purpose is to establish a fair reference against which all modifications can be evaluated.

### M2 — Residual CNN

M2 adds a parameter-free identity shortcut to each feature block. A residual block computes `ReLU(F(x) + x)` instead of `ReLU(F(x))`, where `F(x)` denotes the learned two-convolution transformation. The shortcut provides a direct gradient path and makes identity-like transformations easier to represent. Because the feature block preserves its input shape, no extra projection is needed inside the shortcut. M1 and M2 therefore have identical parameter and convolution/linear MAC counts.

### M3 — Residual CNN with squeeze-and-excitation attention

M3 adds SE gates to the residual feature blocks. Global average pooling summarizes each channel, two small 1 × 1 convolutions form a gating network, and sigmoid produces a weight for each channel. The original feature maps are multiplied by those weights before residual addition. The reduction ratio is 8, with a minimum hidden width of 4. The hypothesis is that channel reweighting may improve feature selection; the gate does not guarantee improved classification or spatial localization.

### M4 — Residual CNN with depthwise separable convolution

M4 replaces the standard spatial convolutions inside the residual feature blocks with a depthwise convolution followed by a pointwise 1 × 1 convolution. The depthwise operation processes each input channel separately, while the pointwise operation mixes channels. For a kernel of size `k × k`, with `Cin` input and `Cout` output channels:

```text
Standard convolution weights  = k² × Cin × Cout
Separable convolution weights = k² × Cin + Cin × Cout
```

These expressions exclude biases and normalization parameters. The stem and downsampling projections are retained. The purpose is to reduce model cost while measuring the associated recognition penalty.

### M5 — Lightweight residual CNN with SE attention

M5 combines depthwise separable convolutions with SE channel attention. It examines whether channel attention can recover some of the representation capacity lost through lightweight convolutions. Its performance is compared separately against M3 and M4 to isolate the contribution of each component in the combined architecture.

### M6 — Corruption-aware residual CNN

M6 uses the best residual architecture selected from M2–M5 by clean validation macro F1. In the recorded experiment this was M2. It is trained from scratch with the same architecture and optimization settings, but with additional synthetic corruption applied to training batches with probability 0.5. One corruption family and a severity between 1 and 3 are sampled for each selected batch. Noise, blur, low light and occlusion are eligible; fog is excluded from training augmentation.

### Model comparison matrix

| ID | Notebook identifier | Residual | SE | Separable | Extra corruption training |
| --- | --- | --- | --- | --- | --- |
| M1 | `M1_plain` | No | No | No | No |
| M2 | `M2_residual` | Yes | No | No | No |
| M3 | `M3_residual_se` | Yes | Yes | No | No |
| M4 | `M4_residual_dw` | Yes | No | Yes | No |
| M5 | `M5_residual_se_dw` | Yes | Yes | Yes | No |
| M6 | `M6_robust_M2_residual` | Yes | No | No | Yes |

M6's identifier depends on the selected residual candidate in a new run. None of the models uses pretrained weights.

## Training configuration

| Setting | Value in recorded run |
| --- | --- |
| Framework | PyTorch / torchvision |
| Random seed | 42 |
| Image size | 32 × 32 RGB |
| Number of classes | 43 |
| Validation fraction | Approximately 20% by class-specific track |
| Batch size | 128 |
| Maximum epochs per model | 15 |
| Early stopping patience | 5 epochs |
| Loss | Multiclass cross-entropy |
| Optimizer | AdamW |
| Initial learning rate | 0.002 |
| Weight decay | 0.0001 |
| Learning-rate scheduler | Cosine annealing |
| Checkpoint criterion | Highest clean validation macro F1 |
| Robust augmentation probability | 0.50 (M6 only) |
| DataLoader workers | 0 |
| Full experiment | `QUICK_RUN = False` |
| Recorded GPU | NVIDIA Tesla T4 |

For every training batch, the input is normalized, augmented, passed through the model and compared against its target labels. Cross-entropy is backpropagated, and AdamW updates model parameters. After each epoch the model is evaluated on clean validation data. The best validation macro-F1 checkpoint is saved, and the cosine schedule updates the learning rate. Early stopping is available, although all six models completed 15 epochs in the recorded run.

Training from scratch with shared settings enables a controlled comparison, but the common settings are not necessarily optimal for every individual architecture.

## Evaluation metrics

| Metric | Definition and purpose |
| --- | --- |
| Accuracy | Correct predictions divided by total predictions; overall recognition performance. |
| Macro precision | Mean class-wise `TP / (TP + FP)`; penalizes incorrect positive predictions across classes. |
| Macro recall | Mean class-wise `TP / (TP + FN)`; measures how well each class is recovered. |
| Macro F1 | Mean of class-wise `2 × precision × recall / (precision + recall)`; balances precision and recall with equal class weighting. |
| Cross-entropy loss | Mean negative log-probability assigned to the true label; measures prediction quality beyond correctness. |
| Mean corrupted accuracy | Arithmetic mean of accuracy over all 25 corruption/severity conditions per model. |
| Mean corrupted macro F1 | Arithmetic mean of macro F1 over the same conditions. |
| Accuracy drop | Clean accuracy minus mean corrupted accuracy, in percentage points. |
| Parameter count | Number of trainable weights and biases. |
| MACs | Estimated multiply-accumulate operations in convolution and linear layers for one input. |
| Approximate FLOPs | Twice the estimated MAC count; not a complete accounting of every operation. |
| Inference latency | Median and 95th-percentile batch-1 model execution time on the recorded device. |

Macro F1 is particularly important because every class receives equal weight despite the imbalanced dataset. It is calculated from the per-class F1 values, not from the harmonic mean of aggregate macro precision and macro recall. Undefined class-level precision/recall/F1 values are handled using `zero_division=0`.

## Validation and model selection

The test set is not used for model selection. First, the best checkpoint of each architecture is chosen by clean validation macro F1. The strongest residual candidate among M2–M5 is then selected by that metric, with smaller parameter count and model name as tie-breakers.

| Model | Best epoch | Validation accuracy (%) | Validation macro F1 (%) |
| --- | ---: | ---: | ---: |
| M1 | 14 | 96.29 | 91.97 |
| M2 | 13 | 94.62 | 90.19 |
| M3 | 14 | 92.67 | 86.59 |
| M4 | 15 | 85.06 | 73.50 |
| M5 | 11 | 83.50 | 76.19 |

M2 is the best residual candidate under this rule. After M6 is trained, M1, M2 and M6 are compared using the following predefined balanced score:

```text
Selection score = (clean validation macro F1
                   + mean severity-3 corrupted validation macro F1) / 2
```

The corrupted component averages macro F1 across all five corruption families at severity 3. Ties are resolved by smaller parameter count and then name.

| Candidate | Clean validation F1 (%) | Corrupted validation F1 (%) | Selection score (%) |
| --- | ---: | ---: | ---: |
| M1 | 91.97 | 73.27 | **82.62** |
| M2 | 90.19 | 66.28 | 78.23 |
| M6 | 89.03 | 71.96 | 80.49 |

**M1 is the final validation-selected model.** The later test comparison describes the performance of all candidates but does not change this selection. M6 is a proposed robustness-oriented improvement relative to its matched parent, not the final overall winner.

## Experimental results

The values below come from the executed full run (`956980291a8d`, seed 42) on a Tesla T4 GPU. They are measured results, rounded for readability. They are not expected or simulated model scores.

### Clean test performance

| Model | Loss | Accuracy (%) | Macro precision (%) | Macro recall (%) | Macro F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 0.1586 | **96.03** | **94.12** | **94.65** | **94.02** |
| M2 | 0.2190 | 94.53 | 92.51 | 91.57 | 91.71 |
| M3 | 0.2332 | 93.73 | 91.06 | 90.89 | 90.42 |
| M4 | 0.5008 | 86.59 | 80.50 | 78.32 | 78.61 |
| M5 | 0.5440 | 85.20 | 80.41 | 78.68 | 78.07 |
| M6 | 0.1916 | 94.00 | 90.82 | 88.65 | 88.72 |

The plain CNN produces the lowest test loss and the highest clean accuracy, precision, recall and macro F1. Residual shortcuts and SE attention do not improve clean recognition under the shared training protocol. The two separable variants have substantially lower clean performance. M6 sacrifices some clean performance relative to M2, consistent with the possibility of a robustness/clean-accuracy trade-off.

### Training dynamics

At the end of epoch 15, the five ordinary models achieve approximately 99.79–100% training accuracy, but their validation accuracy ranges from approximately 83.67% to 96.19%. The depthwise variants have especially large train–validation gaps. This suggests a generalization problem in the recorded setup, rather than an inability to fit the training images. M6 ends at 98.96% training accuracy; its training examples are more challenging because of additional corruption, so its training accuracy is not directly comparable with that of the clean-augmentation models. The reported test metrics use the best checkpoints rather than automatically using the final epoch.

## Ablation studies

Six matched comparisons exceed the course requirement of at least three ablation experiments. Each comparison isolates one architectural or training change. The values represent variant minus control; negative percentage-point changes indicate lower performance. Parameter changes are relative percentages, not percentage points.

| Ablation | Control → variant | Clean accuracy Δ (pp) | Clean macro F1 Δ (pp) | Corrupted accuracy Δ (pp) | Parameters Δ (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Residual shortcut | M1 → M2 | -1.50 | -2.32 | -2.61 | 0.00 |
| SE attention | M2 → M3 | -0.80 | -1.29 | -2.56 | +1.42 |
| Depthwise separable convolution | M2 → M4 | -7.94 | -13.10 | -12.25 | -83.08 |
| SE with depthwise convolution | M4 → M5 | -1.39 | -0.54 | -0.94 | +8.41 |
| Depthwise convolution with SE | M3 → M5 | -8.53 | -12.35 | -10.63 | -81.91 |
| Corruption-aware training | M2 → M6 | -0.53 | -2.98 | +4.40 | 0.00 |

### Interpretation of the six experiments

- **Residual shortcuts (M1 → M2):** the shortcut adds no trainable parameters, but clean macro F1 decreases by 2.32 pp. Residual learning does not offer an observed advantage in this relatively shallow network under the chosen settings.
- **Channel attention (M2 → M3):** SE adds approximately 1.42% more parameters and reduces both clean F1 and mean corrupted accuracy. The experiment does not establish that attention is beneficial here.
- **Lightweight convolution (M2 → M4):** separable convolutions substantially reduce theoretical model cost, but clean macro F1 falls by 13.10 pp. Compression alone does not preserve generalization.
- **Attention in a lightweight network (M4 → M5):** SE improves clean validation F1 by 2.69 pp but lowers clean test F1 by 0.54 pp. This illustrates why validation and independent test results should be distinguished.
- **Lightweight convolution in an attention network (M3 → M5):** even with SE present, separable convolution causes a considerable test performance decrease while reducing parameters by 81.91%.
- **Robust training (M2 → M6):** mean corrupted accuracy increases by 4.40 pp and mean corrupted F1 by 3.41 pp, without adding parameters. Clean accuracy decreases by 0.53 pp. This is the clearest positive result for the intended robustness objective.

These are descriptive comparisons from one seed. They do not establish statistical significance or prove that an architectural technique is universally beneficial or detrimental.

## Robustness analysis

### Synthetic corruption design

The notebook implements five controlled corruption families directly on normalized image tensors. Each has five severity levels, from 1 (mild) to 5 (strong). Severity 0 denotes the original image. Pixel values are clipped to [0, 1].

| Corruption | Implementation | Severity 1 → 5 |
| --- | --- | --- |
| Gaussian noise | Add zero-mean Gaussian noise | Standard deviation: 0.03, 0.06, 0.10, 0.15, 0.20 |
| Horizontal blur | Horizontal averaging filter with replicated border padding | Kernel width: 3, 5, 7, 9, 11 |
| Low illumination | Multiply pixel values by a brightness factor | 0.85, 0.70, 0.55, 0.40, 0.25 |
| Partial occlusion | Replace a randomly positioned square with intensity 0.35 | Square side: 4, 6, 8, 10, 12 pixels |
| Fog-like contrast reduction | Blend image with white intensity | Blend factor: 0.12, 0.24, 0.36, 0.48, 0.60 |

The same seeded corruption generation is used for comparable evaluation conditions. All six models are evaluated on the full official test set at all five severities for each family, giving 150 model-condition evaluations. Fog-like degradation is excluded from M6 training but appears during validation selection and test evaluation, so it is unseen during training, not during the entire development process.

### Aggregate robustness results

| Model | Clean accuracy (%) | Mean corrupted accuracy (%) | Mean corrupted macro F1 (%) | Accuracy drop (pp) |
| --- | ---: | ---: | ---: | ---: |
| M1 | **96.03** | 78.10 | **74.18** | 17.93 |
| M2 | 94.53 | 75.49 | 70.24 | 19.03 |
| M3 | 93.73 | 72.93 | 66.90 | 20.80 |
| M4 | 86.59 | 63.25 | 54.51 | 23.34 |
| M5 | 85.20 | 62.30 | 54.06 | 22.90 |
| M6 | 94.00 | **79.89** | 73.66 | **14.11** |

M6 achieves the highest mean corrupted accuracy and the smallest clean-to-corrupted accuracy drop. M1 remains slightly stronger in mean corrupted macro F1, demonstrating that the choice of aggregate metric matters for an imbalanced dataset.

### Mean accuracy by corruption family

Each entry averages accuracy over the five severity levels of a particular corruption.

| Model | Noise (%) | Blur (%) | Low light (%) | Occlusion (%) | Fog (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 58.63 | 76.35 | **92.30** | 82.85 | **80.37** |
| M2 | 56.42 | 74.65 | 89.38 | 81.08 | 75.94 |
| M3 | 49.78 | 72.30 | 88.48 | 78.93 | 75.17 |
| M4 | 53.16 | 65.50 | 77.25 | 70.59 | 49.74 |
| M5 | 50.01 | 62.90 | 75.90 | 70.69 | 52.02 |
| M6 | **70.92** | **80.67** | 87.11 | **84.11** | 76.65 |

M6 is strongest under noise, horizontal blur and occlusion, whereas M1 is strongest under low illumination and fog-like contrast reduction. At severity-5 Gaussian noise, M6 retains 42.71% accuracy compared with 26.09% for M1. Robust augmentation therefore improves several degradation conditions, but it does not yield the best result for every condition. Synthetic stress tests approximate imaging problems; they are not a replacement for testing on real adverse-weather imagery.

## Computational efficiency

### Model size and measured inference time

| Model | Trainable parameters | MACs (M) | Approx. FLOPs (M) | FP32 parameter size (MiB) | Median latency (ms) | P95 latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 229,315 | 33.108 | 66.216 | 0.875 | **1.169** | 1.955 |
| M2 | 229,315 | 33.108 | 66.216 | 0.875 | 1.327 | 1.517 |
| M3 | 232,577 | 33.111 | 66.222 | 0.887 | 1.814 | 2.156 |
| M4 | **38,803** | **5.571** | **11.141** | **0.148** | 1.466 | 1.705 |
| M5 | 42,065 | 5.574 | 11.147 | 0.160 | 2.052 | 2.242 |
| M6 | 229,315 | 33.108 | 66.216 | 0.875 | 1.202 | **1.370** |

MAC estimates are obtained by counting convolution and linear operations during a forward pass. Approximate FLOPs use the convention of two operations per MAC. Parameter storage is computed from tensor element sizes and excludes checkpoint metadata. The latency benchmark uses batch size 1, a device-resident input, 20 warm-up passes, 80 timed passes and CUDA synchronization. It excludes image decoding, preprocessing and host-to-device transfers.

M4 reduces parameters by 83.08% and MACs by 83.17% compared with M2. However, M4's measured median GPU latency is slightly higher than M2's. Kernel implementation, memory access and launch overhead can influence latency, so reduced theoretical computation does not guarantee faster inference. The timing results apply to this hardware and measurement procedure only.

For the descriptive two-objective comparison of mean corrupted accuracy versus parameter count, M4 and M6 are Pareto-nondominated: no other observed model simultaneously offers fewer or equal parameters and higher or equal corrupted accuracy with a strict improvement in at least one dimension. This analysis is not used to override validation-based model selection.

## Failure case analysis and explainability

### Clean-image errors

The final model correctly classifies 12,129 of the 12,630 official test images, leaving 501 errors. The notebook produces a confusion matrix, per-class classification report and visual examples of successful and unsuccessful predictions.

| True class | Predicted class | Number of errors |
| --- | --- | ---: |
| Beware of ice/snow | Wild animals crossing | 30 |
| No entry | Speed limit 100 | 30 |
| Keep right | Roundabout mandatory | 29 |
| Pedestrians | Children crossing | 26 |
| Priority road | Yield | 25 |
| Speed limit 80 | Speed limit 50 | 25 |
| Speed limit 70 | Speed limit 30 | 23 |
| General caution | Road narrows on right | 20 |

The weakest class recalls include Beware of ice/snow (49.33%, 150 test examples) and Pedestrians (50.00%, 60 test examples). Common visual challenges include similar symbols, closely related speed-limit digits, low contrast and small details after resizing. These are plausible explanations suggested by the examples, not experimentally established causal mechanisms. Some incorrect predictions receive softmax confidence above 99%, showing that confidence is not a guarantee of correctness.

### Paired corruption-induced failures

The same final-model test examples are evaluated before and after severity-3 Gaussian noise. A total of 4,754 examples that were correctly classified when clean become incorrect after corruption, approximately 39.20% of the 12,129 clean-correct images. The paired analysis provides a direct illustration of sensitivity to degradation while holding the underlying image and class label constant.

### Grad-CAM visualization

Gradient-weighted Class Activation Mapping (Grad-CAM) is applied to the final feature stage. Gradients of the predicted class logit with respect to the feature maps are spatially averaged to obtain channel importance weights. The weighted maps are summed, passed through ReLU, resized to the input resolution and overlaid on the image.

Correct examples often emphasize regions around the sign and its symbols, while some dark misclassified examples produce coarse or diffuse activations. Grad-CAM provides qualitative evidence about class-relevant regions, not a proof of causal reasoning. Since the baseline and validation-selected final model are both M1, their displayed heatmaps are identical; no improvement in localization between these two models is claimed.

## Reproducing the experiments

### Software requirements

- Python with a compatible PyTorch and torchvision installation.
- NumPy, pandas, Matplotlib, Pillow and scikit-learn.
- IPython and Jupyter Notebook/JupyterLab, or Google Colab.
- A CUDA-capable GPU is recommended for full training and robustness evaluation. CPU execution is supported but can be slower.
- Internet access for the initial GTSRB download, plus sufficient local storage and RAM for the downloaded archives, image tensors and generated outputs.

The recorded environment is included in the notebook's generated `metadata/environment.json`:

| Component | Recorded version |
| --- | --- |
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| Device | CUDA / Tesla T4 |

These are recorded versions, not a guarantee that identical wheels are available on all systems. Install a mutually compatible PyTorch/torchvision pair for the intended hardware using the [official installation instructions](https://pytorch.org/get-started/locally/).

### Option 1 — Google Colab

1. Download `Traffic_Sign_Recognition.ipynb` from this repository.
2. Open [Google Colab](https://colab.research.google.com/) and upload the notebook.
3. Select **Runtime → Change runtime type → GPU** (T4 if available).
4. Inspect the configuration cell and keep the full-run settings below.
5. Select **Runtime → Run all**. The dataset downloads automatically and the notebook executes training and evaluation sequentially.
6. At the end, download the generated results ZIP and save a copy of the executed notebook.

To persist completed models across Colab sessions, uncomment the Drive mounting and `OUTPUT_ROOT` lines in the configuration cell. Completed checkpoints can then be reused in a subsequent session if the run configuration matches. Colab availability, session length and GPU quota vary; no fixed runtime is guaranteed.

### Option 2 — Local Jupyter environment

Download or clone the repository and open a terminal in its directory. Create a virtual environment if desired:

```bash
python -m venv .venv
```

Activate the environment (`source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\activate` in Windows Command Prompt). Install PyTorch and torchvision using the official instructions for your platform, then install the remaining dependencies:

```bash
python -m pip install numpy pandas matplotlib pillow scikit-learn ipython jupyter
jupyter notebook Traffic_Sign_Recognition.ipynb
```

Select the appropriate Python kernel and execute the cells in order. The notebook automatically uses CUDA when available and otherwise falls back to CPU.

### Configuration for the full experiment

```python
SEED = 42
QUICK_RUN = False
IMAGE_SIZE = 32
NUM_CLASSES = 43
VAL_FRACTION = 0.20
BATCH_SIZE = 128
EPOCHS = 2 if QUICK_RUN else 15
PATIENCE = 5
LR = 0.002
WEIGHT_DECAY = 1e-4
ROBUST_PROB = 0.50
NUM_WORKERS = 0
REUSE_COMPLETED = True
```

`QUICK_RUN = True` uses two epochs and three robustness severity levels instead of five. It is intended for debugging only, not for reproducing the reported full results. To force a complete retraining, set `REUSE_COMPLETED = False`.

### Reproducibility safeguards

The notebook seeds Python, NumPy and PyTorch, including CUDA generators, and uses deterministic PyTorch settings where possible. It keeps separate seeded generators for training data order, geometric augmentation and corruption generation. Training/validation track assignments and class mappings are recorded. A run ID is derived from the experiment configuration, including the PyTorch and torchvision versions. A completed model is reused only when its checkpoint, history and completion metadata are present and the recorded settings match.

The checked-in notebook already includes the original output cells and narrative interpretations. A fresh execution replaces these outputs and may produce different numerical values due to library versions, hardware, dataset contents and nondeterministic operations. The explanatory Markdown refers to the original run, so update its measured interpretations if a substantially different run is performed. The original checkpoint archive is not part of the four-file repository structure; a fresh execution generates new checkpoints and exports.

### Prediction on a cropped traffic sign

After executing the model-loading and inference cells, provide a local image to the notebook's `predict_image` function:

```python
from PIL import Image

display(predict_image(Image.open('my_sign.jpg'), top_k=3))
```

The function converts the image to RGB, resizes it, normalizes the pixels, evaluates the loaded model and returns a table containing class IDs, class names and the top softmax confidence scores. The input should contain a cropped sign belonging to one of the supported categories. This function does not detect signs or reject unknown categories reliably.

## Notebook outputs and artifacts

The following directories and files are generated locally by the notebook; they are not additional required files in the repository.

```text
traffic_data/                        # Downloaded GTSRB data
traffic_results/
├── <run_id>/
│   ├── checkpoints/                 # Best model states and completion metadata
│   ├── figures/                     # Dataset, learning curves, robustness and error plots
│   ├── metadata/                    # Configuration, environment, class and model mappings
│   ├── tables/                      # Training histories, metrics and ablation comparisons
│   └── research_summary.txt         # Automatically generated summary of measured results
└── traffic_sign_results_<run_id>.zip
```

The recorded full run has ID `956980291a8d`. Its key generated tables include:

| Output | Purpose |
| --- | --- |
| `split_manifest.csv` | Image-level split and physical-sign track assignments |
| `dataset_class_counts.csv`, `split_class_counts.csv` | Dataset and partition class distributions |
| `history_<model>.csv`, `all_training_history.csv` | Per-epoch training and validation metrics |
| `architecture_validation.csv` | Initial architecture ranking |
| `validation_corruption_results.csv` | Severity-3 validation stress tests |
| `final_selection_validation.csv` | Final validation-only selection scores |
| `clean_test_metrics.csv` | Independent clean test metrics |
| `clean_test_predictions.csv` | Per-image clean predictions |
| `ablation_clean.csv`, `ablation_robustness.csv` | Matched ablation differences |
| `corrupted_test_metrics.csv`, `robustness_summary.csv` | Per-condition and aggregate corruption results |
| `efficiency.csv`, `master_comparison.csv` | Model costs, timing and combined comparison |
| `class_report_M1_plain.csv`, `top_confusions_final.csv` | Class-wise results and frequent confusions in the recorded run |
| `paired_noise_failures.csv` | Clean-correct examples that become incorrect under noise |

All principal plots are displayed directly in the executed notebook, including training/validation loss and accuracy curves, macro-F1 curves, ablation plots, severity-response curves, the corruption heatmap, the efficiency trade-off plot, confusion matrices, failure cases and Grad-CAM overlays.

## Contributions

The main contributions of this course project are:

1. A track-aware split that prevents shared development tracks across training and validation.
2. A common modular CNN implementation supporting standard, residual, attention-enhanced and separable feature blocks.
3. A controlled experimental comparison of six training configurations with six matched ablations.
4. A corruption stress-test protocol spanning five degradation families and five severity levels.
5. A validation-only selection procedure that keeps the independent test set separate from model choice.
6. Joint analysis of recognition accuracy, class-balanced performance, model storage, theoretical computation and measured inference latency.
7. Qualitative and quantitative failure analysis using confusion matrices, paired perturbations and Grad-CAM.
8. A reproducible notebook that saves configurations, checkpoints, split manifests, training histories and evaluation artifacts automatically.

These are contributions of the implemented comparative study, not claims of a novel state-of-the-art architecture or guaranteed real-world improvement.

## Limitations and future work

| Limitation | Possible extension |
| --- | --- |
| One random seed; no confidence intervals or significance tests | Repeat experiments using multiple seeds and report mean and standard deviation. |
| Shared 15-epoch training budget | Investigate longer training and architecture-specific hyperparameter tuning. |
| 32 × 32 inputs may lose fine details | Compare higher resolutions while measuring computational cost. |
| Unequal class representation | Evaluate weighted cross-entropy or class-balanced sampling. |
| Unresolved difference in development image count | Verify dataset archive version, provenance and completeness. |
| Synthetic image degradation | Test against real nighttime, weather-degraded and motion-blurred images. |
| Latency measured on a single GPU | Benchmark actual target devices and include end-to-end preprocessing and transfer. |
| Uncalibrated softmax confidence | Study calibration and uncertainty estimation on held-out data. |
| Classification of cropped signs only | Extend to sign detection and recognition in complete road scenes as a separate project. |

The project is intended for academic evaluation. It is not a validated autonomous-driving or traffic-safety system, and it should not be used to make real-world driving decisions.

## Conclusion

The experiments show that a more complicated CNN does not necessarily perform better on GTSRB under a fixed training protocol. The baseline M1 remains the preferred model according to the predefined validation criterion and achieves the best clean test accuracy (96.03%) and macro F1 (94.02%). The residual and attention variants do not improve clean recognition in this run.

Robust training offers a measurable benefit for corrupted-image recognition: M6 improves mean corrupted accuracy by 4.40 percentage points over its matched residual parent and achieves the best overall corrupted accuracy (79.89%). Depthwise separable convolution offers a different benefit by reducing model parameters and MACs by approximately 83%, although it incurs a substantial accuracy penalty and does not guarantee lower inference latency.

The results therefore support three different choices depending on the objective: M1 for the predefined balanced model-selection criterion and clean recognition, M6 for the highest observed mean corrupted accuracy, and M4 for the smallest model. A successful architectural study must account for negative results and trade-offs rather than report only improvements.

## References

1. Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition. *Neural Networks, 32*, 323–332. [GTSRB dataset](https://benchmark.ini.rub.de/gtsrb_dataset.html).
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*. [Paper](https://arxiv.org/abs/1512.03385).
3. Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation Networks. *CVPR*. [Paper](https://arxiv.org/abs/1709.01507).
4. Howard, A. G., et al. (2017). MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications. [Paper](https://arxiv.org/abs/1704.04861).
5. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*. [Paper](https://arxiv.org/abs/1610.02391).
6. [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html) and [torchvision GTSRB dataset documentation](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.GTSRB.html).
