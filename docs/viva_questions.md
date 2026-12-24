# Viva Questions and Answers — Road Damage Detection Using YOLO

Beginner-friendly answers for the ANN / Deep Learning project viva.

## Artificial Neural Networks & Deep Learning

**1. What is an Artificial Neural Network (ANN)?**  
A computational model inspired by the brain, made of interconnected artificial neurons. Each neuron
computes a weighted sum of inputs plus a bias, applies a non-linear activation function, and passes the
result onward. Training adjusts the weights to minimise a loss.

**2. What is Deep Learning?**  
Deep learning uses ANNs with many stacked layers that automatically learn hierarchical representations
from data, instead of relying on hand-crafted features.

**3. What is a Convolutional Neural Network (CNN)?**  
A neural network specialised for images that uses convolution layers to scan local patches with learnable
filters, producing feature maps while sharing parameters across the image.

**4. What is the convolution operation?**  
A small filter (kernel, e.g. 3×3) slides over the image, computing element-wise multiplications and a
sum at every position to produce a feature map.

**5. What are filters and feature maps?**  
A filter is a small learnable weight matrix detecting a pattern (edge, texture, shape). Sliding one filter
over the image produces one feature map showing where that pattern occurs.

**6. Why are CNNs better than fully connected networks for images?**  
Parameter sharing drastically reduces the number of weights, local connectivity preserves spatial
structure, and translation equivariance lets the same detector work anywhere in the image.

**7. What is an activation function? Which one does YOLO use?**  
A non-linear function applied after linear operations so the network can model complex patterns. YOLO11
mainly uses SiLU (`x * sigmoid(x)`), with sigmoid for class probabilities.

**8. What is pooling / striding?**  
Operations that downsample feature maps (reduce height/width). They cut computation, enlarge the
receptive field, and help the network focus on dominant features.

**9. What is feature extraction?**  
Learning useful representations from raw pixels: early layers detect edges and colours, deeper layers
combine them into object parts and whole objects. In YOLO the backbone does this.

**10. How does a neural network learn (training)?**  
Forward pass computes predictions and loss; backpropagation computes gradients of the loss with respect
to every weight; an optimizer updates the weights; this repeats over many batches and epochs.

**11. What is backpropagation?**  
An application of the chain rule to compute gradients layer by layer from the output back to the input,
giving each weight its contribution to the error.

**12. What is a loss function? What loss does YOLO use?**  
A function measuring prediction error. YOLO uses a composite loss: CIoU box loss, Distribution Focal Loss (DFL) for
the box sides, and binary cross-entropy for classification. YOLO11 has no objectness loss; YOLOv5 and earlier did.

**13. What is an optimizer? Which one is used here?**  
An algorithm that updates weights using gradients. We use `optimizer="auto"`; for our run
it selected **AdamW** (learning rate 0.00125), which adapts the step size per weight. It is combined with cosine
learning-rate decay.

**14. What is the difference between an epoch, a batch, and an iteration?**  
An epoch is one full pass over the training set; a batch is a subset processed together; an iteration is
one optimizer update (one batch).

**15. What is overfitting and how do we reduce it?**  
Overfitting means performing well on training data but poorly on unseen data. We reduce it with data
augmentation, weight decay, early stopping (`patience`), and evaluating on a separate validation split.

**16. What is transfer learning? Why did we use it?**  
Reusing a model pretrained on a large dataset (COCO) and fine-tuning it on our target dataset. It
converges faster and needs less data/compute than training from random weights — important on an RTX 4050
6 GB laptop GPU.

## Object Detection and YOLO

**17. What is object detection?**  
A task that locates every object of interest with a bounding box and assigns a class label and confidence
score to each box.

**18. Why is YOLO not just an image classifier?**  
A classifier outputs one label for the whole image. YOLO predicts multiple bounding boxes with individual
class probabilities in one pass, which is required when an image has several cracks
or potholes.

**19. What does YOLO stand for and why is it called single-stage?**  
"You Only Look Once". It predicts boxes and classes directly in a single forward pass, unlike two-stage
detectors (e.g. Faster R-CNN) that first propose regions and then classify them.

**20. Describe the three main parts of YOLO11.**  
(1) **Backbone** (`Conv`, `C3k2`, `SPPF`, `C2PSA`): CNN feature extraction plus spatial attention; (2) **Neck** (FPN/PAN): multi-scale
feature fusion; (3) **Head**: anchor-free, decoupled branches for bounding-box regression and
classification at three scales (no objectness branch).

**21. What is bounding-box regression?**  
Predicting continuous coordinates `(x_center, y_center, width, height)` of the box around an object,
trained with an IoU-based loss against the ground-truth box.

**22. What is object classification in YOLO?**  
Assigning a class probability distribution over the four damage classes (D00, D10, D20, D40) for each
predicted box, via sigmoid outputs and binary cross-entropy loss.

**23. What is Intersection over Union (IoU)?**  
`IoU = area(prediction ∩ ground truth) / area(prediction ∪ ground truth)`, ranging from 0 to 1. It
measures how well a predicted box overlaps the true box.

**24. What is Non-Maximum Suppression (NMS)?**  
A post-processing step that keeps the highest-confidence box and removes other overlapping boxes of the
same class whose IoU exceeds a threshold, avoiding duplicate detections.

**25. What is a confidence threshold and what happens when you change it?**  
The minimum score required to keep a detection. Lowering it shows more detections (higher recall, more
false positives); raising it shows fewer, more certain detections (higher precision, possible missed
damage). It is adjustable in the Streamlit app.

**26. Why did we choose YOLO11s specifically?**  
The `s` (small) variant has about 9.4 million parameters, so it can learn more than nano (2.6 million), yet
it uses only about 4.2 GB of the RTX 4050's 6 GB at batch size 16. We benchmarked both: nano processed 122
images/s and small 72 images/s, so small was affordable within our time budget.

**27. What is the role of the neck (FPN/PAN)?**  
It combines low-level high-resolution features (good for small thin cracks) with high-level semantic
features (good for classifying potholes), giving strong predictions at three object scales.

## Dataset and Metrics

**28. What dataset is used and what are its four classes?**  
The 4-class YOLO export of RDD2022 at `ilyes2027/RDD2022`: D00 longitudinal crack, D10 transverse crack,
D20 alligator crack, and D40 pothole.

**29. What does a YOLO label line look like?**  
`class_id x_center y_center width height`, all coordinates normalised to `[0, 1]` relative to image
width/height. An empty `.txt` file is a valid background (undamaged) image.

**30. Why do we keep empty annotation files?**  
They represent legitimately clean road images. Removing them would bias the dataset by eliminating
negative/background examples and inflate apparent accuracy.

**31. How is the dataset split?**  
26,869 train / 5,758 valid / 5,758 test (70/15/15), merged from six countries and stored in numbered
shard folders. We keep this split unchanged.

**32. What checks were performed on dataset quality?**  
Missing images/labels, corrupted images, malformed label lines, invalid class IDs, out-of-range or
zero-area boxes, empty files, duplicate images (size-grouped MD5), and class imbalance. The audit report
is saved as JSON.

**33. What is class imbalance in this dataset? How does it affect training?**  
D00 longitudinal cracks make up roughly 47% of boxes, far more than other classes. The model may favour
predicting D00; per-class AP and the confusion matrix reveal this. Mitigations include class-weighted
loss, oversampling, or targeted augmentation.

**34. Why don't we use classification accuracy to evaluate this model?**  
Accuracy treats an image as a single label and ignores where objects are and how many there are. Object
detection requires both correct localisation (IoU) and classification for every object, so we use
precision, recall, F1, and mAP.

**35. Define precision, recall, and F1-score.**  
Precision = TP/(TP+FP) (fraction of detections that are correct); Recall = TP/(TP+FN) (fraction of true
damages found); F1 = 2·P·R/(P+R) (balanced harmonic mean).

**36. What are mAP@50 and mAP@50-95?**  
mAP@50 is the mean Average Precision across all four classes at IoU threshold 0.5. mAP@50-95 averages
AP over ten stricter IoU thresholds (0.50 to 0.95), rewarding accurate box localisation.

**37. What does a confusion matrix show in this project?**  
Rows are predicted classes and columns are actual classes (plus background), the Ultralytics convention. Diagonal entries are correct
detections; off-diagonal entries show class confusions (e.g. D00 predicted as D10); the background row
shows missed objects (false negatives).

**38. Which damage type does your model find least often, and why?**  
Potholes: recall is 39.9%, compared with 58.1% for alligator cracks. Potholes are the rarest class in
training (4,628 boxes, compared with 18,201 longitudinal cracks), so the model sees fewer examples. They are
also small: half of them cover less than 0.6% of the photo. Thin cracks are also
difficult because they cover few pixels and lose detail when the photo is resized to 640 pixels.

**39. How does the project work on both Windows and Google Colab?**  
The first cell of each notebook detects `google.colab` in `sys.modules`. Locally it defaults to
`D:\Road_Damage_Detection`; in Colab it mounts Google Drive and uses
`/content/drive/MyDrive/Road_Damage_Detection` for persistent storage. `pathlib` is used throughout and
`workers=2` keeps Windows DataLoader multiprocessing safe.

**40. How do you ensure downloads are resumable and not repeated?**  
`huggingface_hub.hf_hub_download(..., local_dir=...)` stores `.incomplete` files in the local HF cache for
resume, and the notebook checks for existing non-empty files before downloading, skipping them.

**41. What does `models/best.pt` contain and how is it used?**  
It is the checkpoint with the highest validation fitness from training. Notebook 03 loads it for test
evaluation and the Streamlit app loads it to run inference on uploaded images.

**42. What happens in the Streamlit app if no damage is detected or the model is missing?**  
If no detection exceeds the confidence threshold, a friendly "No road damage detected" message is shown.
If `models/best.pt` is missing, the app displays an error explaining that Notebook 02 must be run first,
instead of crashing.

**43. Did you find any problem in the dataset, and how did you fix it?**  
Yes. The class called "pothole" in the Hugging Face copy actually held worn road markings, manholes and repairs. We
noticed because the USA, Norway and Czech photos had zero "potholes", and the pictures did not show any. We compared the
labels with the authors' official files, removed the 10,705 wrong boxes, added the 6,544 real pothole boxes and trained again.
