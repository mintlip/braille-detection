# Braille symbol detection in physical document images

Each box in this dataset covers two Braille letters, such as `ba` or `bi`. We compared five detectors on 105 letter pairs and tested whether matching the detected regions against training examples helped distinguish similar dot patterns.

The [notebook](PaperRM_pipeline.ipynb) covers data preparation, training and evaluation. It opens in replay mode so the reported scores can be checked on a CPU.

## Run the notebook

**Locally** (Python 3.12): open the repository folder in VS Code, select a Python environment and install the dependencies in that environment.

```sh
python -m pip install -r requirements.txt
```

Keep [recorded.zip](reference/recorded.zip) in the `reference` folder. Open `PaperRM_pipeline.ipynb`, leave `MODE = "replay"` and run all cells.

**In Colab:** upload the notebook, then use the Files panel to upload `recorded.zip` from the `reference` folder into the runtime's working directory. Leave it compressed. Run all cells on a CPU runtime and download `PaperRM_Results.zip` before closing the session.

Replay starts from the saved detections. It reruns the post-processing, checks the predictions and recomputes the metrics. The archive contains row images, annotations, predictions, training histories and timings. It does not contain trained weights. FPS comes from the original RTX 4060 Laptop GPU run.

## Data split

Each of the 21 sheets contains five rows of ten pairs. We used the source annotations to mask everything outside a single row on a 640 × 640 canvas. The split measures performance on other rows of the **same sheets**. Page segmentation and performance on new documents remain untested.

| Split | Rows on each sheet | Original rows | Original boxes |
| --- | --- | ---: | ---: |
| Training | 2–4 | 63 | 630 |
| Validation | 1 | 21 | 210 |
| Test | 5 | 21 | 210 |

We added two copies of each training row: one rotated by either −5° or +5°, the other blurred with a 5 × 5 Gaussian kernel. This gave 189 training images and 1,890 boxes. Validation and test rows were left unaugmented.

## Results

YOLOX-Nano had the highest validation mAP50–95 among the five detectors. The left panel compares the original detector outputs. The right panel shows the effect of adding cross-class suppression and template matching on the test rows.

![Detector mAP50–95 on validation and test rows, and test mAP50–95 after template matching](results/map_comparison.png)

For YOLOX-Nano, suppression alone reduced test mAP50–95. The improvement came after the retained regions were relabeled.

| YOLOX-Nano on test rows | mAP50 | mAP50–95 | Micro F1 | FPS |
| --- | ---: | ---: | ---: | ---: |
| Detector | 57.88% | 49.02% | 50.67% | 41.09 |
| + Cross-class NMS | 48.97% | 41.74% | 51.41% | 40.43 |
| + Cross-class NMS and template matching | 95.61% | 81.04% | 68.36% | 24.48 |

Cross-class non-maximum suppression (NMS) removes lower-scoring boxes when their IoU with a retained box exceeds 0.65. Matching compares the image patch at each remaining box with the 630 original training examples, allowing small shifts. It changes the class label only. The box and score stay fixed.

[Validation results](results/validation.csv) · [Test results](results/test.csv) · [Example: Ba](results/yolox_Ba.png) · [Example: Wa](results/yolox_Wa.png)

The CSV files store metrics as fractions. AP uses ranked detections from a score floor of 0.001, with up to 100 detections per image. Precision, recall and F1 use IoU ≥ 0.50 and a score threshold of 0.25. The 0.10 rows show the effect of lowering that threshold.

### Additional checks

- [Transcription errors](results/transcription.csv) count edits after sorting boxes from left to right. The denominators are 420 letters and 210 pairs. The rows contain no word boundaries.
- [Validation sensitivity](results/validation_pa.csv) checks the effect of omitting one ambiguous box on the Pa sheet.
- [Test label sensitivity](results/test_label_sensitivity.csv) compares the source labels with [three readings reviewed after testing](results/test_label_changes.csv). The main tables use all 210 original labels.

We inspected test examples in an earlier YOLO11n run and used one seed. These results describe an exploratory comparison of the five training configurations.

## Train the five models

For a new run, install CUDA builds of PyTorch 2.6.0 and TorchVision 0.21.0, then run `python -m pip install -r requirements-train.txt`. Place the original `Dataset Multi Braille Characters.zip` beside the notebook. The first run downloads the pretrained weights and the pinned YOLOX source.

Set `MODE = "train"`, restart the kernel and run through **Validation Results**. All five models use 120 epochs, seed 42 and the last checkpoint. To evaluate the fifth rows, set `TEST_AFTER_TRAINING = True` in **Held-Out Rows** and run that section and the remaining cells. Training outputs go to `runs/train/` and the exported tables and figures go to `PaperRM_Training_Results.zip`.

| Model | Input size | Batch size | Optimizer |
| --- | ---: | ---: | --- |
| YOLO11n | 640 | 16 | AdamW |
| YOLOv8n | 640 | 16 | AdamW |
| YOLOX-Nano | 640 | 16 | SGD |
| RetinaNet (ResNet-50 FPN) | 800 | 4 | SGD |
| MobileNet-SSD (SSDLite320, MobileNetV3-Large) | 320 | 4 | SGD |

## Dataset

M. A. D. Widyadara, [Dataset Multi Braille Characters, v1](https://doi.org/10.17632/s4pmywvwbc.1), Mendeley Data, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We reconstructed bounding boxes from crop names and dimensions. The included images are resized and masked derivatives; the preprocessing examples also include rotation and blur.

