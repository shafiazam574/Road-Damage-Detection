# Project Report: Road Surface Pothole & Cracks Assessment for Smart Cities Using YOLO-Based Deep Learning

**Course:** Artificial Neural Networks and Deep Learning  
**Team size:** 3 students  
**Dataset:** RDD2022 (4-class YOLO export, `ilyes2027/RDD2022`)  
**Status:** Completed. All numbers come from the files in `results/evaluation_reports/`.

---

## Abstract

Road pavement distress such as cracks and potholes poses safety risks and imposes substantial maintenance
costs on smart cities. This project implements an automated road-damage detection system based on
transfer learning with a lightweight convolutional YOLO detector (YOLO11s). We use the public RDD2022
multi-national road-damage dataset reformatted into normalised YOLO annotations with four target classes
(D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole). The complete Artificial
Neural Network pipeline is demonstrated: dataset download and integrity audit, visualisation, class
distribution analysis, fine-tuning of a COCO-pretrained detector, validation, held-out test evaluation
(precision, recall, F1, mAP@50, mAP@50-95, confusion matrix), and a Streamlit demonstration application
that renders bounding boxes, predicted categories, confidence scores, and per-class counts. On the 5,758 held-out
test images the model reached 53.0% mAP@50, with 58.4% precision and 51.0% recall.

## 1. Introduction

Timely detection of pavement damage enables proactive maintenance, reduces vehicle damage and accident
risk, and supports smart-city asset management. Manual inspection by trained surveyors is expensive,
slow, and inconsistent. Recent advances in deep learning and convolutional neural networks allow
vehicle-mounted and drone cameras to automatically localise and classify multiple damage regions per
image in real time.

## 2. Problem Statement

Given an unconstrained road image, design a system that:
1. Detects every visible instance of four pavement damage categories,
2. Returns axis-aligned bounding boxes, class labels, and confidence scores,
3. Counts detections per category, and
4. Supports testing on previously unseen road images through an interactive interface.

## 3. Literature and Background Overview

- **CNNs:** LeCun et al. (1989) and Krizhevsky et al. (2012, AlexNet) established convolution, pooling,
  and deep feature learning as the foundation of modern computer vision.
- **YOLO:** Redmon et al. (2016) introduced single-stage object detection; subsequent versions (YOLOv5,
  YOLOv8, YOLO11 by Ultralytics) improved the CNN backbone, feature-pyramid neck, and decoupled head.
- **Transfer learning:** Pretraining on large generic datasets (ImageNet, COCO) and fine-tuning on a
  domain-specific dataset reduces training time and improves accuracy when labelled target data is limited.
- **Road damage detection:** The CRDDC2022 challenge and RDD2022 dataset (Arya et al., 2022) benchmarked
  multi-national road damage detection across six countries using the 4-class D00/D10/D20/D40 taxonomy.
  Many challenge entries adopted YOLO-family detectors due to their speed/accuracy balance.

## 4. Dataset Description

We use the 4-class YOLO export of RDD2022 hosted at `ilyes2027/RDD2022` (CC BY-SA 4.0), derived from
the publicly labelled RDD2022 release (38,385 images, 59,167 boxes as published, ~11.1 GB). The export preserves the
70/15/15 split (26,869 train, 5,758 valid, 5,758 test) and stores images and YOLO `.txt` labels in
`shard_NNN` subdirectories. Labels use `class x_center y_center width height` with values normalised to
`[0, 1]`; empty label files represent clean road frames.

| ID | Code | Name | Train boxes (after the repair below) |
|---|---|---|---|
| 0 | D00 | Longitudinal crack | 18,201 |
| 1 | D10 | Transverse crack | 8,386 |
| 2 | D20 | Alligator crack | 7,526 |
| 3 | D40 | Pothole | 4,628 |

**Label error found and repaired.** In this export, class 3 is named `pothole` but does not contain potholes. We
compared all 59,167 boxes with the authors' official annotation files (Figshare, doi:10.6084/m9.figshare.21431547). The
three crack classes were correct. Of the 10,705 class 3 boxes, only 2 were D40; the rest were worn road markings
(D43/D44), manholes (D50), repairs and other codes. The 6,544 real D40 boxes had been dropped. `scripts/fix_labels.py`
removes the wrong boxes and adds the official D40 boxes, giving 55,006 boxes. Images, crack labels and the split are
unchanged, and the export's own labels are kept in `data/labels_hf_original`.

Notebook 01 audits the downloaded copy for missing labels, corrupted images, invalid boxes/class IDs,
empty background labels, duplicate images, and class imbalance, and saves a report to
`results/evaluation_reports/dataset_audit.json`.

## 5. Methodology

1. **Environment setup:** Python venv, CUDA-enabled PyTorch, Ultralytics, OpenCV, Hugging Face Hub.
2. **Data acquisition:** Resumable, idempotent `hf_hub_download` into `dataset/RDD2022`; original split
   kept, pothole labels repaired from the official release; `data.yaml` regenerated with resolved absolute paths.
3. **Exploratory analysis:** per-split statistics, country prefix counts, image and bounding-box
   visualisations, class distribution plots, quality audit.
4. **Modelling:** Transfer learning from `yolo11s.pt` (COCO). YOLO11 consists of a CNN backbone
   (`Conv`, `C3k2`, `SPPF`, `C2PSA`), an FPN/PAN neck, and a decoupled detection head for box regression and
   classification, followed by confidence thresholding and NMS.
5. **Training:** `imgsz=640`, `batch=16`, `epochs=20`, `seed=42`, `workers=2` (Windows), AdamW (chosen by `optimizer="auto"`),
   early stopping `patience=8`, AMP, best/last checkpoint saving. Validation runs every epoch on `valid`.
6. **Evaluation:** `model.val(split="test")` on the held-out 5,758-image test split for precision,
   recall, F1-score, mAP@50, mAP@50-95, class-wise AP, and confusion matrix.
7. **Deployment:** Streamlit app loading `models/best.pt` for interactive inference.

## 6. CNN and YOLO Architecture

See `docs/ANN_concepts.md` for detailed definitions of convolution, filters, feature maps, activation
functions, pooling, backpropagation, loss functions, optimizers, IoU, NMS, and confidence thresholds,
plus a full backbone → neck → head architecture diagram.

In summary, the CNN backbone extracts multi-scale feature maps from the road image; the neck fuses
high-level semantic information with fine spatial detail; and the detection head predicts bounding-box
coordinates and four class probabilities at three resolutions. YOLO11 is anchor-free and has no separate objectness
output; the highest class probability serves as the confidence score.

## 7. Implementation

| File | Purpose |
|---|---|
| `notebooks/01_Dataset_Exploration_and_Preprocessing.ipynb` | Download, audit, visualise, generate `data.yaml` |
| `notebooks/02_YOLO_Model_Training.ipynb` | Fine-tune YOLO11s, save checkpoints, plot losses/metrics |
| `notebooks/03_Model_Evaluation_and_Prediction.ipynb` | Test evaluation, confusion matrix, unseen-image inference |
| `scripts/fix_labels.py` | Repair the mislabelled pothole class |
| `scripts/train.py`, `train_config.yaml` | Resumable training and its settings |
| `app/app.py` | Streamlit demonstration UI |
| `data.yaml` | Ultralytics dataset configuration |
| `requirements.txt` | Python dependencies |

Both local Windows and Google Colab execution are supported via automatic environment detection.

## 8. Experiments

- Model initialisation: `yolo11s.pt` (COCO pretrained)
- Settings: 640 px images, batch 16, 20 epochs, AdamW (initial learning rate 0.00125), cosine decay, seed 42
- Data: all 26,869 training images with the repaired pothole labels
- Hardware and time: NVIDIA GeForce RTX 4050 Laptop GPU, about 2.1 hours
- Best epoch: 20. Checkpoints: `models/best.pt`, `models/last.pt`

## 9. Actual Results

| Metric | Test score |
|---|---|
| Precision | 58.4% |
| Recall | 51.0% |
| F1-score | 54.5% |
| mAP@50 | 53.0% |
| mAP@50-95 | 25.6% |

| Class | Precision | Recall | F1 | AP@50 | AP@50-95 |
|---|---|---|---|---|---|
| longitudinal_crack | 57.3% | 52.5% | 54.8% | 53.4% | 28.5% |
| transverse_crack | 54.4% | 53.6% | 54.0% | 51.6% | 23.8% |
| alligator_crack | 64.3% | 58.1% | 61.0% | 62.7% | 31.4% |
| pothole | 57.7% | 39.9% | 47.2% | 44.5% | 18.7% |

| Country | Test images | mAP@50 |
|---|---|---|
| China | 682 | 73.3% |
| United States | 753 | 56.6% |
| Japan | 1,524 | 55.4% |
| Czech | 436 | 32.6% |
| India | 1,166 | 31.0% |
| Norway | 1,197 | 20.5% |

At a confidence threshold of 0.25, the model found 3,974 of 8,088 labelled damages with the
correct class, missed 3,968, gave 146 the wrong class and drew 2,364 boxes where no damage was labelled.

**Earlier models on the same test images.** "China only" is the first YOLO11n baseline. "Wrong pothole labels" has the
same settings as the final model but was trained before the label repair.

| Test metric | China only | Wrong pothole labels | Final model |
|---|---|---|---|
| Precision | 28.0% | 44.6% | 58.4% |
| Recall | 18.1% | 41.2% | 51.0% |
| mAP@50 | 14.0% | 42.1% | 53.0% |
| mAP@50-95 | 6.4% | 21.2% | 25.6% |
| AP@50 longitudinal_crack | 18.4% | 53.9% | 53.4% |
| AP@50 transverse_crack | 16.1% | 51.4% | 51.6% |
| AP@50 alligator_crack | 21.4% | 63.1% | 62.7% |
| AP@50 pothole | 0.0% | 0.1% | 44.5% |

## 10. Discussion

Object-detection metrics differ from classification accuracy because each image can contain multiple
damage regions of different classes and the model must localise them accurately (IoU). Potholes have
the lowest recall in our results; they are also the rarest class in training. Thin cracks are hard too, because they
cover few pixels and blend into pavement texture; D00 accounts for roughly 47% of training boxes, producing class imbalance. Country and camera
variation in RDD2022 also causes domain shift. Correcting the labels raised pothole AP@50
from 0.1% to 44.5%, while the crack scores stayed almost the same.

## 11. Conclusion

The project demonstrates an end-to-end ANN pipeline for automated road damage assessment: verified
dataset preparation, transfer-learned YOLO11s detection, rigorous held-out evaluation, and a practical
Streamlit application. The reproducible notebooks and configuration files allow the team to extend the
baseline with longer training, additional model sizes, or severity estimation.

## 12. References

1. Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2022). *RDD2022: A multi-national
   image dataset for automatic Road Damage Detection*. arXiv:2209.08538.
2. Arya, D., et al. (2021). *RDD2020: A multi-national native resolution road damage dataset*.
   Data in Brief, 38, 107423.
3. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *You Only Look Once: Unified, Real-Time
   Object Detection*. CVPR.
4. LeCun, Y., et al. (1989). *Backpropagation Applied to Handwritten Zip Code Recognition*. Neural Computation.
5. Krizhevsky, A., Sutskever, I., & Hinton, G. (2012). *ImageNet Classification with Deep CNNs*. NeurIPS.
6. Ultralytics. *YOLO11 Documentation* — https://docs.ultralytics.com/models/yolo11/
7. Arya, D., et al. (2022). *RDD2022 official release*. Figshare. https://doi.org/10.6084/m9.figshare.21431547
8. Hugging Face dataset `ilyes2027/RDD2022` — https://huggingface.co/datasets/ilyes2027/RDD2022
