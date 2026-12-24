# Evaluation Report — RDD2022 Held-Out Test Split

- Model weights: `D:\Road_Damage_Detection\models\best.pt`
- Images evaluated: 5758
- Precision: 0.5844
- Recall: 0.5103
- F1-score: 0.5449
- mAP@50: 0.5304
- mAP@50-95: 0.2559

## Class-wise Performance

|   class_id | class_name         |   precision |   recall |   f1_score |   AP50 |   AP50_95 |
|-----------:|:-------------------|------------:|---------:|-----------:|-------:|----------:|
|          0 | longitudinal_crack |      0.5729 |   0.5251 |     0.548  | 0.5337 |    0.2852 |
|          1 | transverse_crack   |      0.5445 |   0.5361 |     0.5403 | 0.516  |    0.2378 |
|          2 | alligator_crack    |      0.643  |   0.581  |     0.6104 | 0.627  |    0.3137 |
|          3 | pothole            |      0.5773 |   0.3992 |     0.472  | 0.4448 |    0.1871 |

## Limitations and Future Improvements
- Weakest class by AP@50: pothole; strongest: alligator_crack.
- Thin cracks cover few pixels, so small box errors reduce IoU sharply.
- Country and camera diversity in RDD2022 causes domain shift; see country_metrics.csv.
- Class imbalance (D00 dominates) can bias predictions; consider class-weighted losses or oversampling.
- Longer training, larger YOLO variants (e.g. YOLO11m) and higher resolution may improve accuracy.
- This project reports the actual measured results only; no metric has been fabricated.
