# IE7615 Deep Learning for AI

Group coursework for **IE7615 Deep Learning for AI**. Two computer-vision milestones share one dataset of 73 everyday object classes (`OBJ001`-`OBJ073`): single-object image classification (Milestone 1) and multi-object detection with YOLOv8 (Milestone 2), plus a Streamlit app for running the detector.

> **Team project / fork.** This is Nikhil Kudupudi's fork of [pjraghuram/IE7615-Deep-Learning-for-AI](https://github.com/pjraghuram/IE7615-Deep-Learning-for-AI). Team: Hemanth Rajaboyina, Jaya Raghu Ram Penugonda, Nikhil Kudupudi, Sri Lakshmi Swetha Jalluri.

## Milestones

| Milestone | Task | Approach | Selected model / result |
|---|---|---|---|
| 1 | Image classification (224x224) | 4 custom CNNs vs. frozen MobileNetV2, ResNet50V2, EfficientNetB0 + Dense head (Keras / TensorFlow) | EfficientNetB0, 92.35% test accuracy (custom CNNs: about 60-68%) |
| 2 | Multi-object detection | Synthetic 3-5 object composites with auto-generated YOLO labels; fine-tune YOLOv8n and YOLOv8s (Ultralytics) | YOLOv8s, test mAP@0.5:0.95 = 0.861 (60 images / 237 boxes) |

Numbers come from `milestone1/results/*.csv` and the team's write-up in [`milestone1/README.md`](milestone1/README.md), which has the full dataset, split, composite, validation and training details for both milestones. Milestone 2 boxes are region-level (the whole 224x224 pasted tile), not tight object boxes.

## Tech stack

| Area | Tools |
|---|---|
| Classification | TensorFlow 2.21, Keras 3.15 |
| Detection | Ultralytics YOLOv8 (8.4.174) |
| Data / plots | NumPy, pandas, Pillow, matplotlib, scikit-learn |
| App | Streamlit |
| Notebooks | Jupyter (ipykernel) |

## Project structure

```text
app.py                      Streamlit demo for the YOLOv8s detector
pyproject.toml / uv.lock    Dependencies (Python >=3.12); requirements.txt mirrors them
milestone1/                 Classification notebooks 1-4, object_names.csv, results/ (CSV + training history JSON)
milestone2/
  configs/data.yaml         YOLO dataset config (73 classes)
  metadata/                 Source audit, split and composite manifests
  notebooks/                YOLOv8 training / evaluation notebook
  results/final/            Curves, confusion matrices and sample test figures for yolov8n and yolov8s
  src/                      Audit, split, composite generation, validation and visualization scripts
```

## Setup

```bash
git clone https://github.com/Nikhil-Kudupudi/IE7615-Deep-Learning-for-AI.git
cd IE7615-Deep-Learning-for-AI
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # or: uv sync
```

## Running

- **Milestone 1:** run the notebooks in `milestone1/` in order (`1_data_loading_and_preprocessing`, `2_simple_cnn`, `3_pretrained_models`, `4_test_and_results`).
- **Milestone 2:** from the repo root run `milestone2/src/audit_source_dataset.py`, `create_source_splits.py`, `generate_final_dataset.py`, `validate_yolo_dataset.py`, then the notebook in `milestone2/notebooks/`.
- **Demo app:** `streamlit run app.py`. It loads `yolov8s_milestone2_best.pt` from the repo root and lets you upload an image and tune confidence / IoU thresholds.

## Not included in the repo

The raw `images_OBJ*` source images, the generated detection dataset (`milestone2/data/generated/`), trained models and weights (`*.pt`, `models/`) are git-ignored. The scripts and `app.py` will not run until you supply the dataset and export the trained YOLOv8s weights yourself (the notebook produces them).

## Known limitations

- No tests or CI.
- Milestone 2 is trained on only 400 synthetic composites; results may not transfer to natural multi-object scenes.
- Both `requirements.txt` and `pyproject.toml` / `uv.lock` are kept; `milestone1/README.md` still shows paths from before the notebooks moved into `milestone1/`.
