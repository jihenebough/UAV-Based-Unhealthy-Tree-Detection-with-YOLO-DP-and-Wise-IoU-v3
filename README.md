# 🌳 YOLO-DP with Wise-IoU v3

### UAV-Based Unhealthy Tree Detection — Bounding Box Regression Optimization





\


## 📌 Project Overview

This project investigates the integration of **Wise-IoU v3** into **YOLO-DP**, a lightweight object detection model designed for unhealthy tree detection using UAV imagery.

The objective is to evaluate whether replacing the original CIoU bounding box regression loss with Wise-IoU v3 can improve object detection performance, particularly for small objects, without increasing model complexity.

### Key Contributions

- Reproduction of the original YOLO-DP model.
- Integration of Wise-IoU v3 into the bounding box regression loss.
- Configurable selection between CIoU and Wise-IoU v3.
- Controlled comparative experiments on the PDT dataset.
- Object-size performance analysis using COCO evaluation metrics.
- Analysis of experimental results and limitations.

## 1. Background and Problem Statement

Unmanned Aerial Vehicles (UAVs) provide an efficient solution for monitoring forests and identifying unhealthy trees.

However, detecting unhealthy trees from aerial images presents several challenges:

- Small and densely distributed objects.
- Complex natural backgrounds.
- Visual similarities between healthy and unhealthy trees.
- Variations in object size.
- Difficult bounding box localization.

The research question addressed in this project is:

> Can Wise-IoU v3 improve the localization and detection of small objects in YOLO-DP without increasing architectural complexity?

## 2. YOLO-DP Architecture

YOLO-DP is derived from YOLOv5 and introduces lightweight architectural components to improve feature extraction and computational efficiency.

### Overall Architecture

```mermaid
flowchart LR
    A["UAV Input Image<br/>640 × 640"] --> B["Backbone<br/>ALSSK / LSK"]
    B --> C["Neck<br/>GhostConv + Feature Fusion"]
    C --> D["Multi-scale<br/>Detection Head"]
    D --> E["Bounding Boxes"]
    D --> F["Confidence Scores"]
    D --> G["Unhealthy Trees"]

    style A fill:#E8F5E9,stroke:#388E3C,color:#222
    style B fill:#E3F2FD,stroke:#1976D2,color:#222
    style C fill:#E3F2FD,stroke:#1976D2,color:#222
    style D fill:#FFF3E0,stroke:#F57C00,color:#222
    style E fill:#F5F5F5,stroke:#757575,color:#222
    style F fill:#F5F5F5,stroke:#757575,color:#222
    style G fill:#E8F5E9,stroke:#388E3C,color:#222
```

*Figure 1 — Simplified YOLO-DP detection architecture.*

### Main Architectural Components

| Component      | Description                                                       |
| -------------- | ----------------------------------------------------------------- |
| Backbone       | Extracts hierarchical visual features from input images           |
| ALSSK          | Enhances spatial feature extraction through lightweight attention |
| SPPF           | Aggregates features at different receptive fields                 |
| GhostConv      | Reduces computational complexity                                  |
| Neck           | Combines features from different spatial resolutions              |
| Detection Head | Predicts objects at multiple scales                               |

The original architecture remains unchanged throughout the experiments.

## 3. Proposed Contribution — Wise-IoU v3

The proposed contribution focuses exclusively on the bounding box regression loss.

The original YOLO-DP model uses Complete Intersection over Union (CIoU). This project introduces Wise-IoU v3 as an alternative regression loss.

### Proposed Architecture

```mermaid
flowchart TD
    A["PDT Dataset"] --> B["Input Images"]
    B --> C["YOLO-DP Backbone"]
    C --> D["YOLO-DP Neck"]
    D --> E["Detection Head"]
    E --> F["Training Loss"]

    F --> G["Classification Loss"]
    F --> H["Objectness Loss"]
    F --> I["Bounding Box Regression"]

    I --> J{"YOLO_BOX_LOSS"}
    J -->|Baseline| K["CIoU"]
    J -->|Proposed| L["Wise-IoU v3"]

    G --> M["Total Loss"]
    H --> M
    K --> M
    L --> M

    M --> N["Backpropagation"]
    N -.->|Update Parameters| C

    style C fill:#E3F2FD,stroke:#1976D2,color:#222
    style D fill:#E3F2FD,stroke:#1976D2,color:#222
    style E fill:#E3F2FD,stroke:#1976D2,color:#222
    style K fill:#EEEEEE,stroke:#757575,color:#222
    style L fill:#FFCDD2,stroke:#D32F2F,stroke-width:3px,color:#222
    style J fill:#FFF3E0,stroke:#F57C00,color:#222
    style M fill:#E8F5E9,stroke:#388E3C,color:#222
```

*Figure 2 — Proposed integration of Wise-IoU v3 into the YOLO-DP training process. The proposed modification is highlighted in red.*

### Wise-IoU v3 Principle

Wise-IoU v3 introduces a dynamic non-monotonic focusing mechanism that adjusts the contribution of bounding box predictions according to their relative localization quality.

```mermaid
flowchart TD
    A["Predicted Bounding Box"] --> B["Compare with Ground Truth"]
    B --> C["Calculate Relative Outlier Degree"]
    C --> D["Dynamic Focusing Mechanism"]

    D --> E["High-quality Prediction"]
    D --> F["Ordinary-quality Prediction"]
    D --> G["Low-quality Prediction"]

    E --> H["Reduced Gradient Gain"]
    F --> I["Higher Gradient Gain"]
    G --> J["Reduced Gradient Gain"]

    H --> K["Bounding Box Regression"]
    I --> K
    J --> K

    style E fill:#E8F5E9,stroke:#388E3C,color:#222
    style F fill:#FFF3E0,stroke:#F57C00,color:#222
    style G fill:#FFEBEE,stroke:#D32F2F,color:#222
    style I fill:#BBDEFB,stroke:#1976D2,stroke-width:3px,color:#222
```

*Figure 3 — Conceptual illustration of the Wise-IoU v3 dynamic focusing mechanism.*

The mechanism aims to:

- Reduce excessive influence from low-quality predictions.
- Reduce the contribution of already well-localized predictions.
- Focus learning on ordinary-quality predictions.
- Improve the effectiveness of bounding box regression.

### CIoU vs. Wise-IoU v3

| Feature                         | CIoU | Wise-IoU v3 |
| ------------------------------- | ---- | ----------- |
| Bounding box regression         | Yes  | Yes         |
| Overlap consideration           | Yes  | Yes         |
| Center-distance consideration   | Yes  | Yes         |
| Explicit aspect-ratio penalty   | Yes  | No          |
| Dynamic focusing mechanism      | No   | Yes         |
| Non-monotonic gradient gain     | No   | Yes         |
| Additional inference parameters | None | None        |

### Implementation

The proposed modification is implemented in:

`utils/loss.py`

An environment variable allows switching between the two regression losses.

```python
self.box_loss_type = os.getenv(
    "YOLO_BOX_LOSS", "ciou"
)
```

The original CIoU-based objectness target is preserved to isolate the effect of changing the bounding box regression loss.

## 4. Dataset — PDT

The experiments use the low-resolution (LL) subset of the PDT dataset.

PDT is a UAV-based object detection dataset designed for identifying unhealthy trees affected by pests and diseases.

### Dataset Characteristics

| Characteristic    |     Value |
| ----------------- | --------: |
| Total images      |     5,670 |
| Total annotations |   114,307 |
| Image resolution  | 640 × 640 |
| Training images   |     4,536 |
| Validation images |       567 |
| Test images       |       567 |
| Number of classes |         1 |
| Class name        | unhealthy |

### Dataset Distribution

```mermaid
pie showData
    title PDT Dataset Split
    "Training — 80%" : 4536
    "Validation — 10%" : 567
    "Testing — 10%" : 567
```

*Figure 4 — Distribution of images across training, validation and test sets.*

### Dataset Samples

\<!-- Add original PDT dataset samples to assets/pdt_samples.png. Uncomment the following image after adding the file.  ![PDT dataset samples]\(assets/pdt_samples.png)  -->

The dataset contains aerial images with multiple unhealthy trees of different sizes and spatial distributions.

One test image containing an invalid annotation was excluded during evaluation. The final evaluation contains 566 valid images and 11,557 object annotations.

**Dataset:** [https://huggingface.co/datasets/qwer0213/PDT_dataset](https://huggingface.co/datasets/qwer0213/PDT_dataset)

## 5. Experimental Workflow

```mermaid
flowchart TD
    A["PDT Dataset — LL"] --> B["Dataset Preparation"]
    B --> C["Training / Validation / Testing"]

    C --> D["YOLO-DP + CIoU"]
    C --> E["YOLO-DP + Wise-IoU v3"]

    D --> F["Training — 30 Epochs"]
    E --> G["Training — 30 Epochs"]

    F --> H["Best CIoU Checkpoint"]
    G --> I["Best Wise-IoU Checkpoint"]

    H --> J["Test Set Evaluation"]
    I --> J

    J --> K["Global Detection Metrics"]
    J --> L["COCO Size-based Metrics"]

    K --> M["Comparative Analysis"]
    L --> M

    M --> N["Results and Conclusion"]

    style D fill:#E3F2FD,stroke:#1976D2,color:#222
    style E fill:#FFCDD2,stroke:#D32F2F,color:#222
    style K fill:#FFF3E0,stroke:#F57C00,color:#222
    style L fill:#FFF3E0,stroke:#F57C00,color:#222
    style N fill:#E8F5E9,stroke:#388E3C,color:#222
```

*Figure 5 — Complete experimental workflow.*

### Experimental Configuration

Both experiments were conducted under identical training conditions.

| Configuration   | Baseline     | Proposed     |
| --------------- | ------------ | ------------ |
| Architecture    | YOLO-DP      | YOLO-DP      |
| Regression loss | CIoU         | Wise-IoU v3  |
| Dataset         | PDT LL       | PDT LL       |
| Epochs          | 30           | 30           |
| Batch size      | 4            | 4            |
| Image size      | 640 × 640    | 640 × 640    |
| Optimizer       | SGD          | SGD          |
| Random seed     | 42           | 42           |
| Initialization  | From scratch | From scratch |

### Hardware and Software

| Component        | Configuration                  |
| ---------------- | ------------------------------ |
| GPU              | NVIDIA GeForce RTX 3050 Laptop |
| GPU memory       | 6 GB                           |
| Python           | 3.10.11                        |
| PyTorch          | 2.5.1                          |
| CUDA             | 12.1                           |
| Operating system | Windows                        |

## 6. Project Structure

```text
YOLO-DP-WiseIoU/
├── data/
│   ├── hyps/
│   └── pdt.yaml
├── models/
│   ├── common.py
│   ├── yolo.py
│   └── yolov5-DP.yaml
├── utils/
│   ├── loss.py
│   ├── metrics.py
│   └── ...
├── results/
│   ├── CIoU/
│   │   ├── results.png
│   │   ├── results.csv
│   │   ├── confusion_matrix.png
│   │   ├── PR_curve.png
│   │   ├── hyp.yaml
│   │   └── opt.yaml
│   ├── WiseIoU/
│   │   ├── results.png
│   │   ├── results.csv
│   │   ├── confusion_matrix.png
│   │   ├── PR_curve.png
│   │   ├── hyp.yaml
│   │   └── opt.yaml
│   └── comparison/
│       ├── comparison_sizes.png
│       └── comparison_sizes.csv
├── train.py
├── val.py
├── detect.py
├── export.py
├── evaluate_sizes.py
├── requirements.txt
├── requirements_experiment.txt
├── setup.cfg
├── .gitignore
├── LICENSE
└── README.md
```

The dataset, trained weights, virtual environment and generated training directories are excluded from version control.

## 7. Installation

### Create a Virtual Environment

```powershell
python -m venv .venv
```

### Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install PyTorch with CUDA Support

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Verify GPU Availability

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

The `requirements_experiment.txt` file provides a snapshot of the original experimental environment.

## 8. Dataset Preparation

Download the PDT dataset and organize the LL subset as follows:

```text
datasets/
└── PDT/
    └── LL/
        └── YOLO_txt/
            ├── train/
            │   ├── images/
            │   └── labels/
            ├── val/
            │   ├── images/
            │   └── labels/
            └── test/
                ├── images/
                └── labels/
```

Configure `data/pdt.yaml`:

```yaml
path: datasets/PDT/LL/YOLO_txt

train: train/images
val: val/images
test: test/images

nc: 1
names: ['unhealthy']
```

Adjust the dataset path if a different local directory is used.

## 9. Model Training

### Baseline — CIoU

```powershell
$env:YOLO_BOX_LOSS = "ciou"

python train.py --cfg models/yolov5-DP.yaml --data data/pdt.yaml --weights= --hyp results/CIoU/hyp.yaml --epochs 30 --batch-size 4 --imgsz 640 --device 0 --workers 0 --optimizer SGD --seed 42 --name baseline_ciou_30
```

### Proposed Approach — Wise-IoU v3

```powershell
$env:YOLO_BOX_LOSS = "wiou"

python train.py --cfg models/yolov5-DP.yaml --data data/pdt.yaml --weights= --hyp results/CIoU/hyp.yaml --epochs 30 --batch-size 4 --imgsz 640 --device 0 --workers 0 --optimizer SGD --seed 42 --name contribution_wiou_30
```

The same architecture, dataset and hyperparameter configuration are used for both experiments.

## 10. Model Evaluation

### Evaluate CIoU

```powershell
python val.py --data data/pdt.yaml --weights runs/train/baseline_ciou_30/weights/best.pt --task test --imgsz 640 --batch-size 4 --device 0 --workers 0 --name test_baseline_ciou
```

### Evaluate Wise-IoU v3

```powershell
python val.py --data data/pdt.yaml --weights runs/train/contribution_wiou_30/weights/best.pt --task test --imgsz 640 --batch-size 4 --device 0 --workers 0 --name test_contribution_wiou
```

## 11. Experimental Results

### Global Detection Performance

| Metric     | YOLO-DP + CIoU | YOLO-DP + Wise-IoU v3 | Difference |
| ---------- | -------------: | --------------------: | ---------: |
| Precision  |      **85.5%** |                 85.4% |    −0.1 pp |
| Recall     |          79.4% |             **80.1%** |    +0.7 pp |
| mAP\@50    |          89.4% |             **89.5%** |    +0.1 pp |
| mAP\@50:95 |          57.0% |                 57.0% |     0.0 pp |

Wise-IoU v3 achieves a slight improvement in recall while maintaining comparable overall detection performance.

### Model Complexity

| Metric              |      CIoU | Wise-IoU v3 |
| ------------------- | --------: | ----------: |
| Parameters          | 4,993,774 |   4,993,774 |
| Layers after fusion |       178 |         178 |
| GFLOPs              |      11.1 |        11.1 |

The proposed modification does not increase inference model complexity.

### Training Performance

#### Baseline — CIoU



*Figure 6 — Training and validation curves using CIoU.*

#### Proposed Approach — Wise-IoU v3



*Figure 7 — Training and validation curves using Wise-IoU v3.*

### Precision-Recall Comparison

| CIoU | Wise-IoU v3 |
| ---- | ----------- |
|      |             |

*Figure 8 — Precision-recall curves for both training configurations.*

### Confusion Matrices

| CIoU | Wise-IoU v3 |
| ---- | ----------- |
|      |             |

*Figure 9 — Confusion matrices for both training configurations.*

### Qualitative Detection Results

\<!-- Add predictions from both models on the same test images.

\| Ground Truth | CIoU | Wise-IoU v3 |
\|---|---|---|
\| ![Ground Truth]\(assets/ground_truth.jpg) | ![CIoU Predictions]\(assets/ciou_predictions.jpg) | ![Wise-IoU Predictions]\(assets/wiou_predictions.jpg) |

\-->

A qualitative comparison can complement quantitative metrics by illustrating differences in bounding box localization, missed detections and false positives.

## 12. Object-Size Performance Analysis

A complementary evaluation was conducted using the COCO evaluation protocol.

### Object-Size Categories

```mermaid
flowchart LR
    A["Test Annotations<br/>11,557 Objects"] --> B["Small Objects<br/>4,235"]
    A --> C["Medium Objects<br/>7,300"]
    A --> D["Large Objects<br/>22"]

    B --> E["Area below 32² pixels"]
    C --> F["Area between 32² and 96² pixels"]
    D --> G["Area above 96² pixels"]

    style B fill:#FFEBEE,stroke:#D32F2F,color:#222
    style C fill:#E3F2FD,stroke:#1976D2,color:#222
    style D fill:#E8F5E9,stroke:#388E3C,color:#222
```

*Figure 10 — Object-size distribution using COCO area categories.*

### Average Precision

| Metric    |   CIoU | Wise-IoU v3 | Difference |
| --------- | -----: | ----------: | ---------: |
| AP        | 55.19% |      55.12% |   −0.07 pp |
| AP50      | 87.01% |      86.91% |   −0.11 pp |
| AP75      | 64.45% |      64.39% |   −0.06 pp |
| AP Small  | 48.41% |      48.25% |   −0.16 pp |
| AP Medium | 58.86% |      58.99% |   +0.13 pp |
| AP Large  | 53.39% |      56.32% |   +2.92 pp |

### Average Recall

| Metric    |   CIoU | Wise-IoU v3 | Difference |
| --------- | -----: | ----------: | ---------: |
| AR Small  | 59.65% |      58.76% |   −0.89 pp |
| AR Medium | 67.23% |      67.23% |     ≈ 0 pp |
| AR Large  | 63.64% |      69.09% |   +5.45 pp |

### Visual Comparison



*Figure 11 — Comparison of average precision and average recall according to object size.*

The COCO evaluation protocol differs from the standard YOLO evaluation protocol. Their absolute metric values should not be directly compared.

### Reproduce the Size-Based Evaluation

Export CIoU predictions:

```powershell
python val.py --data data/pdt.yaml --weights runs/train/baseline_ciou_30/weights/best.pt --task test --imgsz 640 --batch-size 4 --device 0 --workers 0 --save-json --name ciou_json --exist-ok
```

Export Wise-IoU predictions:

```powershell
python val.py --data data/pdt.yaml --weights runs/train/contribution_wiou_30/weights/best.pt --task test --imgsz 640 --batch-size 4 --device 0 --workers 0 --save-json --name wiou_json --exist-ok
```

Run the evaluation script:

```powershell
python evaluate_sizes.py
```

### Size-Based Evaluation Pipeline

```mermaid
flowchart LR
    A["YOLO Annotations"] --> B["COCO Ground Truth JSON"]
    C["CIoU Predictions JSON"] --> E["COCO Evaluation"]
    D["Wise-IoU Predictions JSON"] --> E
    B --> E
    E --> F["AP / AR by Object Size"]
    F --> G["Comparison CSV"]
    F --> H["Comparison Figure"]

    style E fill:#E3F2FD,stroke:#1976D2,color:#222
    style G fill:#E8F5E9,stroke:#388E3C,color:#222
    style H fill:#E8F5E9,stroke:#388E3C,color:#222
```

*Figure 12 — Complementary COCO evaluation pipeline.*

## 13. Discussion

The experimental results indicate that Wise-IoU v3 maintains comparable overall detection performance while slightly improving global recall.

| Observation                              | Interpretation                                          |
| ---------------------------------------- | ------------------------------------------------------- |
| Recall increases by 0.7 pp               | Slightly more ground-truth objects are detected         |
| mAP\@50 increases by 0.1 pp              | Comparable overall detection performance                |
| mAP\@50:95 remains unchanged             | No observed improvement at the reported precision       |
| Small-object AP decreases                | The initial research hypothesis is not confirmed        |
| Medium-object performance remains stable | Limited effect on medium objects                        |
| Large-object AP and AR increase          | Promising observation, but based on only 22 annotations |
| Model complexity remains unchanged       | No additional inference computational cost              |

The results demonstrate that replacing the regression loss alone does not necessarily improve small-object detection.

## 14. Limitations and Future Work

### Limitations

- Training limited to 30 epochs due to hardware constraints.
- Experiments conducted with a single random seed.
- Evaluation restricted to the PDT LL subset.
- Limited number of large-object annotations.
- No statistical significance analysis.

### Future Work

- Extend training to longer schedules.
- Evaluate multiple random seeds.
- Experiment with additional datasets and image resolutions.
- Investigate Wise-IoU focusing parameters.
- Compare alternative bounding box regression losses.
- Explore architectural improvements for small-object detection.

## 15. Conclusion

This project successfully integrates Wise-IoU v3 into YOLO-DP and establishes a controlled experimental comparison with the original CIoU regression loss.

The proposed approach achieves comparable overall detection performance, with a slight improvement in recall and no increase in model complexity.

Although the initial hypothesis concerning small-object detection was not confirmed, the experiments provide useful insights into the influence of bounding box regression losses on object detection performance across different object sizes.

## 16. References

**YOLO-DP and PDT Dataset**

Zhou, M., Xing, R., Han, D., Qi, Z., and Li, G. (2024). *PDT: UAV Target Detection Dataset for Pests and Diseases Tree.*

- Paper: [https://arxiv.org/abs/2409.15679](https://arxiv.org/abs/2409.15679)
- Repository: [https://github.com/RuiXing123/PDT_CWC_YOLO-DP](https://github.com/RuiXing123/PDT_CWC_YOLO-DP)
- Dataset: [https://huggingface.co/datasets/qwer0213/PDT_dataset](https://huggingface.co/datasets/qwer0213/PDT_dataset)

**Wise-IoU**

Tong et al. (2023). *Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism.*

- Paper: [https://arxiv.org/abs/2301.10051](https://arxiv.org/abs/2301.10051)
- Repository: [https://github.com/Instinct323/Wise-IoU](https://github.com/Instinct323/Wise-IoU)

**YOLOv5**

- Repository: [https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)

**COCO Evaluation API**

- Repository: [https://github.com/cocodataset/cocoapi](https://github.com/cocodataset/cocoapi)

## 17. Author

**Jihene Boughammoura**

Academic Deep Learning Project — 2026

Deep Learning · Computer Vision · Object Detection · Artificial Intelligence

## 18. License and Acknowledgments

This academic project builds upon the original YOLO-DP, YOLOv5 and Wise-IoU research.

The original YOLOv5 source files identify GPL-3.0 as their license. Original copyright and license notices must be preserved.

Redistribution of third-party components remains subject to their respective licenses and permissions.

All credit for the original architectures, algorithms and datasets belongs to their respective authors.

---

*Academic research project focused on experimental evaluation and reproducibility in computer vision.*

## Visual Experimental Results

### CIoU — Training Curves

![CIoU Training](results/CIoU/results.png)

### Wise-IoU v3 — Training Curves

![Wise-IoU Training](results/WiseIoU/results.png)

### Precision-Recall Comparison

| CIoU | Wise-IoU v3 |
|---|---|
| ![CIoU](results/CIoU/PR_curve.png) | ![Wise-IoU](results/WiseIoU/PR_curve.png) |

### Confusion Matrices

| CIoU | Wise-IoU v3 |
|---|---|
| ![CIoU](results/CIoU/confusion_matrix.png) | ![Wise-IoU](results/WiseIoU/confusion_matrix.png) |

### Performance by Object Size

![Object Size Comparison](results/comparison/comparison_sizes.png)


## Qualitative Detection Results

### PDT Dataset — Ground Truth

![PDT Dataset](assets/ground_truth.jpg)

### YOLO-DP with CIoU

![CIoU Predictions](assets/ciou_predictions.jpg)

### YOLO-DP with Wise-IoU v3

![Wise-IoU Predictions](assets/wiou_predictions.jpg)

### Visual Comparison

| CIoU | Wise-IoU v3 |
|---|---|
| ![Baseline](assets/ciou_predictions.jpg) | ![Proposed](assets/wiou_predictions.jpg) |

