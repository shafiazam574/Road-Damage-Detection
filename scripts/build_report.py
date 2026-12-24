"""Build docs/Road_Damage_Detection_Report.docx from the measured results (needs python-docx, matplotlib)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
RES, REP = ROOT / "results", ROOT / "results" / "evaluation_reports"
FIG = RES / "report_figures"
FIG.mkdir(exist_ok=True)
NICE = {"longitudinal_crack": "D00 Longitudinal crack", "transverse_crack": "D10 Transverse crack",
        "alligator_crack": "D20 Alligator crack", "pothole": "D40 Pothole"}
CODES = ["D00", "D10", "D20", "D40"]

# ---------- measured results ----------
load = lambda name: json.loads((REP / name).read_text(encoding="utf-8"))
test, status, audit = load("evaluation_metrics.json"), load("training_status.json"), load("dataset_audit.json")
classes = pd.read_csv(REP / "class_wise_metrics.csv")
errors = pd.read_csv(REP / "error_breakdown.csv", index_col=0)
country = pd.read_csv(REP / "country_metrics.csv").replace({"country": {"Czech": "Czech Republic"}})
compare = pd.read_csv(REP / "baseline_comparison.csv", index_col=0)
stats = pd.read_csv(REP / "dataset_statistics.csv")
hist = pd.read_csv(RES / "runs" / status["run"] / "results.csv")
hist.columns = hist.columns.str.strip()
assert status["run"] == "yolo11s_rdd2022_corrected", "Results come from the wrong run"
assert int(stats["total_boxes"].sum()) == 55006, "Dataset statistics were made before the label repair"
pct = lambda v: f"{100 * v:.1f}%"
best, worst = classes.loc[classes.AP50.idxmax()], classes.loc[classes.AP50.idxmin()]
pothole = classes[classes.class_name == "pothole"].iloc[0]
top, low = country.iloc[0], country.iloc[-1]
last = hist.iloc[-1]
found, missed, wrong, total = (errors[c].sum() for c in ("found_correct_class", "missed", "wrong_class", "true_boxes"))

# ---------- figures made for the report ----------
def class_examples():
    """One labelled test photo per class, with only that class's boxes drawn."""
    data = ROOT / "dataset" / "RDD2022" / "data"
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    picks = {}
    for lbl in sorted((data / "labels" / "test").rglob("*.txt"), key=lambda p: p.name[::-1]):
        rows = [list(map(float, l.split())) for l in lbl.read_text().splitlines()]
        for k in range(4):
            area = sum(r[3] * r[4] for r in rows if r[0] == k)
            if k not in picks and 0.03 < area < 0.3 and all(v[0] != lbl for v in picks.values()):
                photo = Image.open((data / "images" / lbl.relative_to(data / "labels")).with_suffix(".jpg")).convert("L")
                if ("China_MotorBike" in lbl.name) if k < 3 else (np.asarray(photo).mean() > 100 and "Japan" in lbl.name):
                    picks[k] = (lbl, [r for r in rows if r[0] == k])
        if len(picks) == 4:
            break
    for k, ax in enumerate(axes.ravel()):
        lbl, rows = picks[k]
        img = Image.open((data / "images" / lbl.relative_to(data / "labels")).with_suffix(".jpg")).convert("RGB")
        w, h = img.size
        draw = ImageDraw.Draw(img)
        for _, x, y, bw, bh in rows:
            draw.rectangle([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h],
                           outline=(255, 40, 40), width=max(2, w // 200))
        ax.imshow(img.resize((640, 640)))
        ax.set_title(list(NICE.values())[k], fontsize=12)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIG / "class_examples.jpg", dpi=130)
    plt.close()


def architecture():
    fig, ax = plt.subplots(figsize=(10, 2.7))
    boxes = [("Road photo\n640 x 640", "#e8eef5"), ("Backbone\nfinds edges, textures\nand damage patterns", "#cfe0f3"),
             ("Neck\njoins fine detail with\nlarge-scale context", "#cfe0f3"),
             ("Head\npredicts boxes and\n4 class scores", "#cfe0f3"),
             ("Confidence filter\nand NMS", "#e8eef5"), ("Boxes, damage type\nand confidence", "#d8efdc")]
    for i, (text, color) in enumerate(boxes):
        ax.add_patch(plt.Rectangle((i * 1.75, 0), 1.5, 1, facecolor=color, edgecolor="#1f3a5f"))
        ax.text(i * 1.75 + 0.75, 0.5, text, ha="center", va="center", fontsize=8.3)
        if i:
            ax.annotate("", (i * 1.75, 0.5), (i * 1.75 - 0.25, 0.5), arrowprops={"arrowstyle": "->", "color": "#1f3a5f"})
    ax.set_xlim(-0.05, 10.3)
    ax.set_ylim(-0.1, 1.1)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIG / "architecture.png", dpi=180)
    plt.close()


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    losses = ["box_loss", "cls_loss", "dfl_loss"]
    axes[0].plot(hist.epoch, hist[[f"train/{l}" for l in losses]].sum(axis=1), "o-", ms=3, label="Training")
    axes[0].plot(hist.epoch, hist[[f"val/{l}" for l in losses]].sum(axis=1), "s-", ms=3, label="Validation")
    axes[0].set(title="Total loss (lower is better)", xlabel="Epoch", ylabel="Loss")
    for col, name in (("precision(B)", "Precision"), ("recall(B)", "Recall"), ("mAP50(B)", "mAP@50"), ("mAP50-95(B)", "mAP@50-95")):
        axes[1].plot(hist.epoch, 100 * hist[f"metrics/{col}"], "o-", ms=3, label=name)
    axes[1].set(title="Validation scores (higher is better)", xlabel="Epoch", ylabel="Score (%)", ylim=(0, 100))
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "training_curves.png", dpi=170)
    plt.close()


class_examples(), architecture(), curves()

# ---------- document helpers ----------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2.5)
normal = doc.styles["Normal"]
normal.font.name, normal.font.size = "Times New Roman", Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
normal.paragraph_format.space_after, normal.paragraph_format.line_spacing = Pt(8), 1.15
for name, size, before in (("Heading 1", 16, 18), ("Heading 2", 13, 12)):
    st = doc.styles[name]
    st.font.name, st.font.size, st.font.bold, st.font.color.rgb = "Times New Roman", Pt(size), True, RGBColor(0x1F, 0x3A, 0x5F)
    st.element.rPr.rFonts.attrib.clear()
    st.element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    st.element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(6)
cap_style = doc.styles["Caption"]
cap_style.font.name, cap_style.font.size, cap_style.font.color.rgb = "Times New Roman", Pt(10), RGBColor(0x40, 0x40, 0x40)
number = {"Figure": 0, "Table": 0}


def field(par, code):
    for kind, text in (("begin", None), (None, code), ("separate", None), ("end", None)):
        run = par.add_run()
        el = OxmlElement("w:fldChar" if kind else "w:instrText")
        if kind:
            el.set(qn("w:fldCharType"), kind)
        else:
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def P(text, style=None):
    par = doc.add_paragraph(style=style)
    if style is None:
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for i, part in enumerate(text.split("**")):
        par.add_run(part).bold = i % 2 == 1
    return par


H1, H2 = (lambda t: doc.add_heading(t, 1)), (lambda t: doc.add_heading(t, 2))
B, N = (lambda t: P(t, "List Bullet")), (lambda t: P(t, "List Number"))


def caption(kind, text, keep=False):
    number[kind] += 1
    par = doc.add_paragraph(f"{kind} {number[kind]}: {text}", style="Caption")
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.keep_with_next = keep


def F(path, text, width=16.0, max_height=19.0):
    w, h = Image.open(path).size
    par = doc.add_paragraph()
    par.alignment, par.paragraph_format.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, True
    par.add_run().add_picture(str(path), width=Cm(min(width, max_height * w / h)))
    doc.inline_shapes[-1]._inline.docPr.set("descr", text)
    caption("Figure", text)


def T(text, header, rows, widths):
    caption("Table", text, keep=True)
    table = doc.add_table(rows=1, cols=len(header), style="Table Grid")
    table.alignment, table.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    for r, values in enumerate([header] + rows):
        cells = table.rows[0].cells if r == 0 else table.add_row().cells
        for c, (cell, value) in enumerate(zip(cells, values)):
            cell.width = Cm(widths[c])
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(2)
            par.paragraph_format.keep_with_next = r < len(rows)
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = par.add_run(str(value))
            run.font.size, run.bold = Pt(10.5), r == 0
            if r == 0:
                shade = OxmlElement("w:shd")
                for key, val in (("val", "clear"), ("color", "auto"), ("fill", "D9E4F0")):
                    shade.set(qn(f"w:{key}"), val)
                cell._tc.get_or_add_tcPr().append(shade)
    header_row = OxmlElement("w:tblHeader")
    table.rows[0]._tr.get_or_add_trPr().append(header_row)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def confusion_figure():
    """Readable version of the confusion matrix counts saved by Notebook 03."""
    cm = pd.read_csv(RES / "confusion_matrix" / "confusion_matrix.csv", index_col=0).values
    names = [n.replace(" ", "\n") for n in NICE.values()]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(cm / np.maximum(cm.sum(axis=0), 1), cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            if not i == j == 4:
                share = cm[i, j] / cm[:, j].sum()
                ax.text(j, i, f"{int(cm[i, j]):,}", ha="center", va="center", fontsize=13, color="white" if share > 0.5 else "black")
    ax.set_xticks(range(5), names + ["No labelled\ndamage"], fontsize=9)
    ax.set_yticks(range(5), names + ["Missed"], fontsize=9)
    ax.set_xlabel("True class", fontsize=11)
    ax.set_ylabel("Predicted class", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG / "confusion_matrix.png", dpi=170)
    plt.close()


confusion_figure()
for shot in ("app_2", "sample"):  # trim empty space
    im = Image.open(RES / "app_screenshots" / f"{shot}.png").convert("RGB")
    im.crop((0, 80, im.width, 1290)).save(FIG / f"{shot}.png")

# ---------- content (page 1 is left blank for the title page) ----------
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
sec.different_first_page_header_footer = True
foot = sec.footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(foot, "PAGE")
contents = doc.add_paragraph()
run = contents.add_run("Table of Contents")
run.bold, run.font.size, run.font.color.rgb = True, Pt(16), RGBColor(0x1F, 0x3A, 0x5F)
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

H1("Abstract")
P(f"Cracks and potholes make roads unsafe and expensive to maintain, and checking them by hand is slow. This project builds "
  f"a deep learning system that finds road damage in photos. We fine-tuned a YOLO11s object detector on the RDD2022 dataset, "
  f"which has 38,385 road photos from six countries, to detect longitudinal cracks, transverse cracks, alligator cracks and "
  f"potholes. While testing, we found that the pothole class in our copy of the dataset was mislabelled, so we repaired it "
  f"from the authors' official release and trained the model again. On {test['images_evaluated']:,} test photos that were not "
  f"used in training, the final model reached a mAP@50 of **{pct(test['mAP50'])}**, precision of {pct(test['precision'])} and "
  f"recall of {pct(test['recall'])}. A web application lets a user upload a photo and see the detected damage.")

H1("1. Introduction")
P("Road surfaces crack under traffic and weather. Small cracks let water in, and over time they grow into potholes that "
  "damage vehicles and cause accidents. Repairs are cheaper when damage is found early, but inspecting a whole city by eye "
  "takes many people, and two inspectors may judge the same road differently.")
P("Cameras on cars, motorbikes and drones can photograph roads quickly. Deep learning can then examine the photos "
  "automatically. This project applies that idea using a convolutional neural network (CNN) that finds each damaged area, "
  "names its type and reports how confident it is.")

H1("2. Problem Statement")
P("Manual road inspection is slow, costly and inconsistent, so damage is often repaired late. The problem is to build a system "
  "that takes one ordinary road photo and automatically:")
for t in ("finds every visible area of damage and draws a box around it;",
          "identifies each one as a longitudinal crack, transverse crack, alligator crack or pothole;",
          "gives a confidence score for each detection and counts the detections of each type."):
    B(t)
P("This is difficult because cracks are thin, damage looks like shadows and patches, and roads, cameras and lighting differ "
  "between countries.")

H1("3. Objectives")
for t in ("Prepare and check a large public road damage dataset.", "Train a YOLO object detection model using transfer learning.",
          "Measure the model on unseen test photos with standard detection metrics.",
          "Study where the model succeeds and fails, by damage type and by country.",
          "Build a simple web application to demonstrate the model."):
    N(t)

H1("4. Dataset")
H2("4.1 Overview")
P("We used RDD2022, a public road damage dataset with photos from Japan, India, the Czech Republic, Norway, the United States "
  "and China [1]. We downloaded a YOLO-format copy from Hugging Face [3], already divided into training (70%), validation "
  "(15%) and test (15%) photos. We kept this split.")
F(FIG / "class_examples.jpg", "The four damage types. Red boxes show the labels for that type only.", 13.5)
rows = [[r.split.capitalize(), f"{r.images:,}", f"{r.empty_labels:,}"] + [f"{getattr(r, f'class_{i}'):,}" for i in range(4)] +
        [f"{r.total_boxes:,}"] for r in stats.itertuples()]
rows.append(["Total"] + [f"{int(stats[c].sum()):,}" for c in ["images", "empty_labels"] + [f"class_{i}" for i in range(4)] + ["total_boxes"]])
T("Photos and labelled boxes after the repair in Section 4.3", ["Split", "Photos", "No damage"] + CODES + ["All boxes"], rows,
  [2.2, 2, 2.2, 1.9, 1.9, 1.9, 1.9, 2.1])
F(RES / "graphs" / "class_distribution.png", "Number of boxes for each damage type and split.", 14)
P("The classes are not balanced. Longitudinal cracks (D00) are the most common and potholes (D40) the least common, so the "
  "model sees far fewer potholes while learning.")
H2("4.2 Data quality checks")
P(f"We checked all {audit['total_images']:,} photos and their label files. We found {audit['corrupted_images']['count']} damaged "
  f"photos, {audit['missing_labels']['count']} missing label files and {audit['invalid_boxes']['count']} invalid boxes. There "
  f"{'was 1 duplicate photo' if audit['duplicate_images']['count'] == 1 else 'were ' + str(audit['duplicate_images']['count']) + ' duplicate photos'}, "
  f"and {audit['duplicates_across_splits'] or 'none'} appeared in two different splits. An empty label file means that the photo shows no "
  f"labelled damage; these photos were kept because they teach the model what an undamaged road looks like.")
H2("4.3 Label error found and corrected")
P("These checks showed that the files were valid, but not that the labels were true. When we tested an early model, it marked "
  "cracked road and painted lines as potholes. We then compared all 59,167 boxes in the Hugging Face copy with the authors' "
  "official annotation files [2]. The three crack classes were correct, but the pothole class was not:")
B("Of its 10,705 boxes, only 2 were real potholes. The others were worn road markings, manhole covers, repairs and other items.")
B("All of the 6,544 real pothole boxes had been left out.")
P("We removed the wrong boxes, added the official pothole boxes and trained the model again from the beginning. The photos, "
  "crack labels and data split did not change. All final results in this report use the corrected labels.")
F(RES / "graphs" / "pothole_label_repair.png", "Random samples of the pothole class before (top) and after (bottom) the correction.")

H1("5. Methodology")
H2("5.1 Convolutional neural networks")
P("A neural network learns by adjusting its weights to reduce its errors. A CNN is a neural network designed for images. Its "
  "filters slide across the photo and produce feature maps that show where a pattern appears. Early layers detect simple edges; "
  "deeper layers combine them into complex shapes such as crack networks. During training, a loss function measures the error, "
  "backpropagation calculates how each weight contributed to it, and an optimizer updates the weights.")
H2("5.2 YOLO11 architecture")
P("An image classifier gives one label to a whole photo. YOLO (You Only Look Once) is an object detector: in one pass, it "
  "predicts the location and class of every object [4]. We used YOLO11s [5], a small version with about 9.4 million "
  "parameters that fits on a laptop GPU.")
F(FIG / "architecture.png", "How the YOLO11 detector processes a road photo.")
B("**Backbone:** convolution layers extract features from the photo at several scales.")
B("**Neck:** combines detailed features, useful for thin cracks, with wider context, useful for large damage.")
B("**Head:** predicts boxes and a score for each of the four classes at three sizes.")
B("**Non-Maximum Suppression (NMS):** removes repeated boxes on the same damage and keeps the most confident one.")
H2("5.3 Transfer learning")
P("Training from random weights needs much more data and time. We started from weights already trained on COCO, a dataset of "
  "about 118,000 everyday photos. The model already recognised general shapes and textures, so it only had to adapt to road damage.")
H2("5.4 Training setup")
cfg = status["config"]
T("Training settings", ["Setting", "Value"], [
    ["Model", "YOLO11s, pretrained on COCO"], ["Image size", f"{cfg['imgsz']} x {cfg['imgsz']} pixels"], ["Batch size", cfg["batch"]],
    ["Epochs", status["epochs_completed"]], ["Optimizer", "AdamW, initial learning rate 0.00125, cosine decay"],
    ["Loss", "Box (CIoU), classification (BCE) and distribution focal loss"],
    ["Augmentation", "Mosaic (off for the last 5 epochs), flips, scaling, colour changes"],
    ["Hardware", "NVIDIA RTX 4050 Laptop GPU (6 GB)"], ["Training time", f"About {status['training_hours']:.1f} hours"]], [4.5, 11])

H1("6. Evaluation Metrics")
P("Accuracy is not suitable here, because one photo can contain several damaged areas and the model must also find where they are. "
  "We used these standard detection metrics:")
for t in ("**IoU (Intersection over Union):** how much a predicted box overlaps the labelled box, from 0 to 1.",
          "**Precision:** the share of predicted boxes that are correct.", "**Recall:** the share of labelled damage that the model finds.",
          "**F1-score:** one number that balances precision and recall.",
          "**mAP@50:** the average precision over all confidence levels, averaged over the four classes. A box counts as correct if "
          "its class is right and its IoU is at least 0.50.",
          "**mAP@50-95:** the same score averaged over stricter IoU limits from 0.50 to 0.95."):
    B(t)

H1("7. Results")
H2("7.1 Training progress")
P(f"The loss measures the model's error. Over {status['epochs_completed']} epochs, validation mAP@50 rose from "
  f"{pct(hist['metrics/mAP50(B)'].iloc[0])} to {pct(last['metrics/mAP50(B)'])}. The best model was saved at epoch {status['best_epoch']}.")
F(FIG / "training_curves.png", "Training and validation loss (left) and validation scores (right) for each epoch.")
H2("7.2 Overall test results")
T(f"Results on {test['images_evaluated']:,} unseen test photos", ["Metric", "Score"],
  [["Precision", pct(test["precision"])], ["Recall", pct(test["recall"])], ["F1-score", pct(test["f1_score"])],
   ["mAP@50", pct(test["mAP50"])], ["mAP@50-95", pct(test["mAP50_95"])]], [5, 4])
P(f"At the reported operating point, about {test['precision'] * 10:.0f} of every 10 boxes drawn by the model are correct, and it finds about "
  f"{test['recall'] * 10:.0f} of every 10 labelled damages.")
H2("7.3 Results for each damage type")
T("Test results by damage type", ["Damage type", "Precision", "Recall", "F1", "AP@50", "AP@50-95"],
  [[NICE[r.class_name], pct(r.precision), pct(r.recall), pct(r.f1_score), pct(r.AP50), pct(r.AP50_95)] for r in classes.itertuples()],
  [5, 2.2, 2.2, 2.2, 2.2, 2.4])
P(f"The model is strongest on {NICE[best.class_name]} ({pct(best.AP50)} AP@50) and weakest on {NICE[worst.class_name]} ({pct(worst.AP50)}). "
  + ("Potholes are the rarest class in the training data. They are also small: half of the labelled potholes cover less than 0.6% of the photo. Both are likely reasons for the low recall."
     if worst.class_name == "pothole" else ""))
F(RES / "graphs" / "classwise_ap.png", "Average precision for each damage type.", 13)
H2("7.4 Confusion matrix and errors")
F(FIG / "confusion_matrix.png",
  "Confusion matrix at a confidence threshold of 0.25. Columns are the true class and rows are the predicted class.", 12.5)
P(f"In this matrix, the model found {int(found):,} of the {int(total):,} labelled damages with the correct type ({pct(found / total)}). "
  f"It missed {int(missed):,} ({pct(missed / total)}) and gave {int(wrong):,} ({pct(wrong / total)}) the wrong type. "
  f"{'Missing damage is therefore a much bigger problem than confusing one type with another. ' if missed > 2 * wrong else ''}"
  f"It also drew {int(errors['false_alarms'].sum()):,} boxes where no damage was labelled.")
H2("7.5 Results for each country")
T("Test results by country", ["Country", "Test photos", "Precision", "Recall", "mAP@50"],
  [[r.country, f"{r.test_images:,}", pct(r.precision), pct(r.recall), pct(r.mAP50)] for r in country.itertuples()], [4, 2.8, 2.8, 2.8, 2.8])
P(f"Performance changes greatly with location: mAP@50 is highest for {top.country} ({pct(top.mAP50)}) and lowest for {low.country} "
  f"({pct(low.mAP50)}). Cameras, viewing angles and road surfaces differ between countries, and so does the amount of training data.")
H2("7.6 Comparison with earlier models")
P("We tested our two earlier models on the same corrected test photos. The first was a smaller model trained only on photos from China. "
  "The second had the same settings as the final model but learned from the wrong pothole labels.")
T("Earlier models and the final model on the same test set", ["Metric"] + list(compare.columns),
  [[NICE[i[6:]] + " AP@50" if i.startswith("AP@50 ") else i] + [pct(v) for v in r] for i, r in zip(compare.index, compare.values)],
  [6] + [3.4] * len(compare.columns))
if "Wrong pothole labels" in compare:
    P(f"Correcting the labels changed pothole AP@50 from {pct(compare.loc['AP@50 pothole', 'Wrong pothole labels'])} to "
      f"**{pct(compare.loc['AP@50 pothole', 'Final model'])}**. The crack scores stayed almost the same. Because the model and settings did not change, this gain came from correcting the labels.")
H2("7.7 Example detections")
P("The photos in the next figure all contain labelled damage and were chosen at random, not for good results. The model finds clear cracks "
  "near the camera, but in three of the eight photos it detects nothing. The figure after it compares the labels with the predictions "
  "for the photos where the model made the most mistakes: here it misses most of the labelled damage, including some cracks that are clearly visible.")
F(RES / "predictions" / "prediction_grid.png", "Detections on eight test photos: two chosen at random for each damage type.", 13.5, 21)
F(RES / "predictions" / "worst_cases.png", "The photos with the most mistakes in a random sample of 60: labels (left) and predictions (right).", 13, 18)

H1("8. Web Application")
P("We built a web application with Streamlit. The user uploads a JPG or PNG photo and presses Detect Damage. The application shows the "
  "original and marked photos side by side, the number of detections of each type, and a table with confidence scores. A slider changes "
  "the confidence threshold: a lower value finds more damage but also gives more false alarms.")
F(FIG / "app_2.png", "The application detecting two types of cracks in an uploaded test photo.", 11.8)
F(FIG / "sample.png", "The application detecting a pothole in one of its sample photos.", 11.8)

H1("9. Discussion")
P(f"The final mAP@50 of {pct(test['mAP50'])} should not be read as an accuracy score, because the model must find, locate and name each "
  "damaged area. RDD2022 is also a hard dataset. In the 2022 international challenge based on it, the best team reached an F1-score of 76% "
  "by combining several models [6]. That result used a different test set, so it is only a rough guide, but it shows that very "
  "high scores are not typical for this task.")
P("The main limitations are:")
for t in ("**Thin cracks:** they cover few pixels, and reducing photos to 640 x 640 pixels removes detail.",
          "**Uneven data:** there are about four times as many longitudinal crack boxes as pothole boxes in the training data.",
          "**Different countries:** results in a new city may be lower than the average reported here.",
          "**Label quality:** some damage may be unlabelled or have an unclear type, which affects both training and testing.",
          "**No severity:** the system does not measure the depth or size of the damage."):
    B(t)

H1("10. Conclusion and Future Work")
P(f"We built a complete road damage detection system, from data checking to a working web application. The final YOLO11s model reached "
  f"{pct(test['mAP50'])} mAP@50 on unseen photos from six countries, with {pct(pothole.AP50)} AP@50 for potholes. The most important lesson was "
  "to look at the data itself: file checks passed, yet one of the four classes was wrong. The system can help "
  "inspectors decide where to look first, but it should support human inspection, not replace it.")
P("Future work could include:")
for t in ("training for longer and at a higher image size to detect thin cracks better;", "adding more pothole photos;",
          "collecting and testing on photos of local roads;", "adding video, GPS location and damage severity."):
    B(t)

H1("References")
for i, t in enumerate((
    "D. Arya, H. Maeda, S. K. Ghosh, D. Toshniwal and Y. Sekimoto, \"RDD2022: A multi-national image dataset for automatic Road Damage Detection,\" arXiv:2209.08538, 2022.",
    "D. Arya et al., \"RDD2022 - The multi-national Road Damage Dataset released through CRDDC 2022,\" Figshare, 2022. doi:10.6084/m9.figshare.21431547.",
    "\"RDD2022: 4-class YOLO export,\" Hugging Face. https://huggingface.co/datasets/ilyes2027/RDD2022",
    "J. Redmon, S. Divvala, R. Girshick and A. Farhadi, \"You Only Look Once: Unified, Real-Time Object Detection,\" CVPR, 2016.",
    "Ultralytics, \"YOLO11 documentation.\" https://docs.ultralytics.com/models/yolo11/",
    "D. Arya et al., \"Crowdsensing-based Road Damage Detection Challenge (CRDDC-2022),\" arXiv:2211.11362, 2022."), 1):
    par = P(f"[{i}] {t}")
    par.paragraph_format.space_after, par.paragraph_format.line_spacing = Pt(3), 1.0
    par.runs[0].font.size = Pt(11)
    par.alignment = WD_ALIGN_PARAGRAPH.LEFT

doc.core_properties.title, doc.core_properties.author = "Road Damage Detection Report", ""
out = ROOT / "docs" / "Road_Damage_Detection_Report.docx"
doc.save(out)
print("saved", out)
