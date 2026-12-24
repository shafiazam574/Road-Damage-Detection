# Project Report: Road Surface Pothole & Cracks Assessment for Smart Cities Using YOLO-Based Deep Learning

**Course:** Artificial Neural Networks and Deep Learning  
**Team size:** 3 students  
**Dataset:** RDD2022 (4-class YOLO export, `ilyes2027/RDD2022`)  
**Status:** Reproducible implementation. Experimental numbers must be filled from the actual run outputs in `results/evaluation_reports/`.

---

## Abstract

Road pavement distress such as cracks and potholes poses safety risks and imposes substantial maintenance
costs on smart cities. This project implements an automated road-damage detection system based on
transfer learning with a lightweight convolutional YOLO detector (YOLO11n). We use the public RDD2022
multi-national road-damage dataset reformatted into normalised YOLO annotations with four target classes
(D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole). The complete Artificial
Neural Network pipeline is demonstrated: dataset download and integrity audit, visualisation, class
distribution analysis, fine-tuning of a COCO-pretrained detector, validation, held-out test evaluation
(precision, recall, F1, mAP@50, mAP@50-95, confusion matrix), and a Streamlit demonstration application
that renders bounding boxes, predicted categories, confidence scores, and per-class counts. All reported
metrics are generated from the actual trained checkpoint; no results are fabricated.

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
the publicly labelled RDD2022 release (38,385 images, 59,167 boxes, ~11.1 GB). The export preserves the
70/15/15 split (26,869 train, 5,758 valid, 5,758 test) and stores images and YOLO `.txt` labels in
`shard_NNN` subdirectories. Labels use `class x_center y_center width height` with values normalised to
`[0, 1]`; empty label files represent clean road frames.

| ID | Code | Name | Train boxes (repository README) |
|---|---|---|---|
| 0 | D00 | Longitudinal crack | 18,201 |
| 1 | D10 | Transverse crack | 8,386 |
| 2 | D20 | Alligator crack | 7,526 |
| 3 | D40 | Pothole | 7,554 |

Notebook 01 audits the downloaded copy for missing labels, corrupted images, invalid boxes/class IDs,
empty background labels, duplicate images, and class imbalance, and saves a report to
`results/evaluation_reports/dataset_audit.json`.

## 5. Methodology

1. **Environment setup:** Python venv, CUDA-enabled PyTorch, Ultralytics, OpenCV, Hugging Face Hub.
2. **Data acquisition:** Resumable, idempotent `hf_hub_download` into `dataset/RDD2022`; original split
   and annotations kept unchanged; `data.yaml` regenerated with resolved absolute paths.
3. **Exploratory analysis:** per-split statistics, country prefix counts, image and bounding-box
   visualisations, class distribution plots, quality audit.
4. **Modelling:** Transfer learning from `yolo11n.pt` (COCO). YOLO11 consists of a CNN backbone
   (`Conv`, `C3k2`, `SPPF`), an FPN/PAN neck, and a decoupled detection head for box regression and
   classification, followed by confidence thresholding and NMS.
5. **Training:** `imgsz=640`, `batch=8`, `epochs=30` (configurable), `seed=42`, `workers=2` (Windows),
   early stopping `patience=10`, AMP, best/last checkpoint saving. Validation runs every epoch on `valid`.
6. **Evaluation:** `model.val(split="test")` on the held-out 5,758-image test split for precision,
   recall, F1-score, mAP@50, mAP@50-95, class-wise AP, and confusion matrix.
7. **Deployment:** Streamlit app loading `models/best.pt` for interactive inference.

## 6. CNN and YOLO Architecture

See `docs/ANN_concepts.md` for detailed definitions of convolution, filters, feature maps, activation
functions, pooling, backpropagation, loss functions, optimizers, IoU, NMS, and confidence thresholds,
plus a full backbone → neck → head architecture diagram.

In summary, the CNN backbone extracts multi-scale feature maps from the road image; the neck fuses
high-level semantic information with fine spatial detail; and the detection head predicts bounding-box
coordinates, objectness, and four class probabilities at three resolutions.

## 7. Implementation

| File | Purpose |
|---|---|
| `notebooks/01_Dataset_Exploration_and_Preprocessing.ipynb` | Download, audit, visualise, generate `data.yaml` |
| `notebooks/02_YOLO_Model_Training.ipynb` | Fine-tune YOLO11n, save checkpoints, plot losses/metrics |
| `notebooks/03_Model_Evaluation_and_Prediction.ipynb` | Test evaluation, confusion matrix, unseen-image inference |
| `app/app.py` | Streamlit demonstration UI |
| `data.yaml` | Ultralytics dataset configuration |
| `requirements.txt` | Python dependencies |

Both local Windows and Google Colab execution are supported via automatic environment detection.

## 8. Experiments

Fill this section with the exact configuration of the run actually performed, copied from
`results/evaluation_reports/training_status.json`:

- Model initialisation: `yolo11n.pt` (COCO pretrained)
- Input resolution / batch / epochs / optimizer / seed: _[insert from training_status.json]_
- Training duration and hardware: _[insert from training_status.json]_
- Checkpoints: `models/best.pt`, `models/last.pt`
- Smoke-test vs full training: _[state clearly which was run]_

## 9. Actual Results

> **Do not fill these values by guessing.** Copy them from
> `results/evaluation_reports/evaluation_metrics.json`, `class_wise_metrics.csv`,
> `training_summary.json`, and `results/confusion_matrix/confusion_matrix.csv` after running
> Notebooks 02 and 03.

| Metric | Value (held-out test split) |
|---|---|
| Precision | _[from evaluation_metrics.json]_ |
| Recall | _[from evaluation_metrics.json]_ |
| F1-score | _[from evaluation_metrics.json]_ |
| mAP@50 | _[from evaluation_metrics.json]_ |
| mAP@50-95 | _[from evaluation_metrics.json]_ |

Class-wise performance and the confusion matrix are saved by Notebook 03 in
`results/evaluation_reports/` and `results/confusion_matrix/`. Example annotated predictions are saved in
`results/predictions/`.

## 10. Discussion

Object-detection metrics differ from classification accuracy because each image can contain multiple
damage regions of different classes and the model must localise them accurately (IoU). Thin cracks
typically yield lower recall than potholes because they cover few pixels and blend into pavement
texture; D00 accounts for roughly 44% of training boxes, producing class imbalance. Country and camera
variation in RDD2022 also causes domain shift. If evaluation results are modest, these are the primary
factors to analyse — metrics must never be manipulated.

## 11. Conclusion

The project demonstrates an end-to-end ANN pipeline for automated road damage assessment: verified
dataset preparation, transfer-learned YOLO11n detection, rigorous held-out evaluation, and a practical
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
7. Hugging Face dataset `ilyes2027/RDD2022` — https://huggingface.co/datasets/ilyes2027/RDD2022
