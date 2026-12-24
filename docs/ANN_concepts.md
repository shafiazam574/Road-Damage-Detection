# ANN and YOLO Concepts Study Guide

This document explains the Artificial Neural Network and Computer Vision concepts underlying the
Road Damage Detection System. It is intended for university ANN coursework and viva preparation.

## 1. Artificial Neural Networks (ANN)

An ANN is inspired by biological neurons. Each artificial neuron receives inputs `x1..xn`, computes a
weighted sum plus bias `z = sum(w_i * x_i) + b`, and applies a non-linear **activation function**
`a = phi(z)`. Layers of such neurons are connected so the output of one layer feeds the next.

- **Input layer:** raw features (for images, pixel values or colour channels).
- **Hidden layers:** learn intermediate representations.
- **Output layer:** produces prediction scores (here: box coordinates and class probabilities).
- **Deep Learning:** ANNs with many stacked layers that learn hierarchical features automatically,
  replacing hand-crafted feature extraction.

## 2. Convolutional Neural Networks (CNN)

A CNN is a specialised ANN for grid-like data such as images.

### 2.1 Convolution Operation
A small matrix of learnable weights called a **filter** or **kernel** (e.g. 3x3) slides ("strides") over
the image. At each position it computes the element-wise product with the local patch and sums the
results to produce one value in a **feature map**. Formally (2D, single channel):

```
F(i, j) = sum_u sum_v I(i + u, j + v) * K(u, v) + b
```

- Early filters learn edges, colour transitions, and simple textures.
- Deeper filters combine these into complex patterns such as crack networks or circular potholes.
- **Parameter sharing:** the same filter is applied everywhere, drastically reducing parameters versus
  a fully connected network.
- **Translation equivariance:** a pattern detected in one location is detected in any other location.

### 2.2 Filters and Feature Maps
Each filter produces one feature map (channel). With `C_in` input channels and `C_out` filters, a
convolutional layer maps `H x W x C_in` to `H' x W' x C_out`. In YOLO11, `Conv` blocks use
`Conv2d + BatchNorm + SiLU`.

### 2.3 Activation Functions
- **ReLU** `max(0, z)`: cheap, avoids vanishing gradients for positive inputs.
- **SiLU / Swish** `z * sigmoid(z)`: smooth, non-monotonic, used throughout modern YOLO; often gives
  better accuracy than ReLU.
- **Sigmoid** `1/(1+e^-z)`: maps to (0, 1) for class probabilities.
- **Softmax:** converts logits into a normalised class probability distribution.

### 2.4 Pooling and Strides
Max-pooling or strided convolutions downsample feature maps, reducing computation and increasing the
receptive field. In YOLO11s, strided `Conv` and `C3k2` blocks downsample by factors of 8, 16 and 32,
producing P3, P4 and P5 feature maps.

### 2.5 Feature Extraction
The **backbone** performs feature extraction: low-level geometry near the input, semantic object parts
deeper in the network. The **neck** aggregates features across scales so small cracks (few pixels) and
large potholes can both be detected.

## 3. Neural Network Training

### 3.1 Loss Functions
A loss measures the discrepancy between predictions and ground truth. YOLO uses a composite loss:
- **Box loss** (CIoU): penalises poor overlap between predicted and true boxes.
- **Classification loss** (Binary Cross-Entropy): penalises wrong class probabilities.
- **Distribution Focal Loss (DFL)**: trains the probability distribution predicted for each box side.

YOLO11 has **no objectness loss**; that belonged to older anchor-based versions such as YOLOv3-v5.

Total loss = weighted sum of these terms; Ultralytics logs them as `box_loss`, `cls_loss`, `dfl_loss`.

### 3.2 Backpropagation
During the forward pass, predictions and loss are computed. Backpropagation applies the chain rule to
compute the gradient of the loss with respect to every weight (`dL/dW`), starting from the output layer
and moving backwards through the network.

### 3.3 Optimizers
An optimizer updates weights using gradients:
- **SGD with momentum**: `W <- W - lr * (grad + momentum * v)`; robust and common for YOLO.
- **Adam / AdamW**: adaptive per-parameter learning rates with decoupled weight decay.
- **MuSGD**: SGD with momentum combined with Muon updates, which orthogonalise the update of weight matrices.

We use `optimizer="auto"`. The installed Ultralytics version selects MuSGD above 10,000 optimizer updates and
AdamW below that. Gradients are accumulated to an effective batch of 64, so our run has about 420 x 20 = 8,400
updates and the training log confirms **AdamW** with initial learning rate 0.00125. The learning rate follows a cosine decay (`cos_lr=True`).

### 3.4 Regularisation and Generalisation
Data augmentation (mosaic, random affine, flip, colour jitter), weight decay, dropout-like operations,
batch normalisation, and early stopping (`patience`) help prevent overfitting on the training split.

## 4. Transfer Learning

Instead of initialising weights randomly and training on 26,869 images from scratch, we load
`yolo11s.pt` pretrained on COCO (80 classes, about 118,000 training images). The pretrained backbone already
encodes generic visual primitives (edges, corners, textures). Fine-tuning adapts the neck and detection
head — and gradually the backbone — to the four RDD2022 damage classes. Benefits: faster convergence,
lower compute, and better performance with limited labelled data.

## 5. YOLO Object Detection

### 5.1 Why YOLO Is Not a Simple Classifier
An image classifier outputs **one label for an entire image**. YOLO is a **detector**: it outputs a
*set* of bounding boxes, each with class probabilities; the highest is its confidence. A single road image may
contain three cracks and two potholes, so a classifier cannot solve the task.

### 5.2 Single-Stage Detection
YOLO divides the image into a grid and predicts boxes and class scores directly in a single forward pass
(hence "You Only Look Once"), unlike two-stage detectors such as Faster R-CNN that first generate region
proposals and then classify them.

### 5.3 YOLO11 Architecture (Backbone → Neck → Head)

```
Road image (640 x 640 x 3)
        |
        v
+----------------------------- BACKBONE -----------------------------+
| Conv(3->16, s=2) -> C3k2 -> Conv(s=2) -> C3k2 -> ... -> SPPF -> C2PSA|
|  Hierarchical CNN feature extraction at strides 8, 16, 32           |
+-----------------------------+---------------------------------------+
                              |
                              v
+----------------------------- NECK ---------------------------------+
| Top-down FPN: upsample + Concat + C3k2 (semantics -> finer maps)    |
| Bottom-up PAN: downsample + Concat + C3k2 (localisation -> deep maps)|
+-----------------------------+---------------------------------------+
             |                 |                  |
        P3 (80x80)        P4 (40x40)         P5 (20x20)
        small damage      medium damage      large damage
             |                 |                  |
             v                 v                  v
+----------------------------- HEAD ---------------------------------+
| Decoupled branches:                                                 |
|   Box regression branch  -> (x, y, w, h) for each anchor/grid cell  |
|   Classification branch  -> P(D00), P(D10), P(D20), P(D40)          |
|   No objectness branch: confidence = highest class probability     |
+---------------------------------------------------------------------+
                              |
                              v
        Confidence thresholding + Non-Maximum Suppression (NMS)
                              |
                              v
        Final detections: boxes + class IDs + confidence scores
```

- **Backbone:** convolution, `C3k2` (CSP-style bottleneck blocks with 2 convolutions), and `SPPF`
  (Spatial Pyramid Pooling Fast) which aggregates multi-scale context.
- **Neck:** Feature Pyramid Network (FPN) and Path Aggregation Network (PAN) fuse features from
  multiple resolutions via upsampling, downsampling and concatenation.
- **Head:** decoupled convolution branches perform **bounding-box regression** (predicting centre
  offsets and width/height, refined with Distribution Focal Loss) and **object classification**
  (sigmoid probabilities for the 4 damage classes).

### 5.4 Bounding-Box Regression
The model predicts parameters of a box `(x_c, y_c, w, h)` (or anchor offsets), trained to match the
ground-truth box using an IoU-based loss. At inference these are decoded to pixel coordinates
`(x1, y1, x2, y2)`.

### 5.5 Intersection over Union (IoU)
```
IoU = Area(Prediction ∩ GroundTruth) / Area(Prediction ∪ GroundTruth)
```
IoU ranges from 0 (no overlap) to 1 (perfect match). Common thresholds: IoU >= 0.5 defines a True
Positive for mAP@50; mAP@50-95 averages thresholds 0.50, 0.55, ..., 0.95.

### 5.6 Non-Maximum Suppression (NMS)
A detector often produces several overlapping boxes for one damage region. NMS sorts candidate boxes
by confidence, keeps the highest-scoring one, and suppresses all other boxes of the same class with
IoU above the NMS threshold (e.g. 0.50–0.60). This yields one clean box per object.

### 5.7 Confidence Thresholds
Predictions whose highest class probability is below a chosen confidence threshold (e.g. 0.25) are discarded.
A low threshold increases recall but also false positives; a high threshold improves precision but may
miss faint cracks. The Streamlit app exposes this threshold interactively.

## 6. Evaluation Metrics

| Metric | Formula / Meaning |
|---|---|
| True Positive (TP) | Correct class, IoU >= threshold |
| False Positive (FP) | Detected object that is wrong class or has no matching ground truth |
| False Negative (FN) | Ground-truth object not detected |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1-score | 2 * Precision * Recall / (Precision + Recall) |
| AP | Area under the Precision–Recall curve for one class |
| mAP@50 | Mean AP over all classes at IoU = 0.50 |
| mAP@50-95 | Mean AP over all classes and 10 IoU thresholds (0.50..0.95) |
| Confusion matrix | True vs predicted class counts including background |

Classification **accuracy** is `(correct image labels) / (all images)` and ignores localisation and
multiple objects per image, so it is not an appropriate metric for object detection.
