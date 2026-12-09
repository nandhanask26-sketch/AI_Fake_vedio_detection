# AI Deepfake Video Detection

A streamlined, single-page **Streamlit** web application for classifying face-cropped video clips as **Real** or **Fake** using a pretrained **ResNeXt-50 + LSTM** spatiotemporal deep learning pipeline in PyTorch.

**Repository:** [https://github.com/nandhanask26-sketch/AI_Fake_vedio_detection](https://github.com/nandhanask26-sketch/AI_Fake_vedio_detection)

---

## Introduction

Deepfake videos can look convincing frame by frame while introducing subtle spatial artifacts and temporal inconsistencies across consecutive frames. This project packages a pretrained CNN + RNN video classification pipeline into an interactive, reproducible web application that runs locally on CPU or CUDA GPU, reports class confidence scores transparently, and clearly communicates model assumptions and limitations.

---

## Problem Statement and Objectives

### Problem Statement
Detecting manipulated facial video requires modeling both spatial anomalies within individual frames and temporal irregularities across frame sequences, while providing an accessible inference interface that avoids misleading or uncalibrated claims.

### Objectives
- Provide a clean, single-page web interface for uploading `.mp4`, `.avi`, `.mov`, and `.mkv` clips and running end-to-end video classification.
- Extract ordered frame sequences consistently and pass them through a pretrained ResNeXt-50 + LSTM classifier without modifying model weights or inference behavior.
- Display clear prediction results, relative softmax confidence scores, compute device, processing latency, and sampled frames from the analyzed clip.
- Maintain a minimal, reproducible, and well-documented GitHub repository free of large binary artifacts, datasets, and credentials.

---

## My Contributions

**Maintainer:** **Nandhana S K** ([GitHub: nandhanask26-sketch](https://github.com/nandhanask26-sketch)) — B.Tech Artificial Intelligence and Data Science, Chennai Institute of Technology (Expected Graduation: 2028)

While the underlying `DeepfakeDetector` architecture, training notebook, pretrained weights, and validation metrics originate from the upstream open-source project acknowledged below, my verified engineering and repository maintenance contributions include:

- **Streamlit Interface Refactoring ([app.py](app.py)):** Simplified the original multi-page prototype into a focused single-page video analysis interface with file upload validation (`mp4`, `avi`, `mov`, `mkv`), session-state reset on new uploads, automatic temporary file cleanup, compute device reporting (`CPU`/`CUDA`), processing time tracking, confidence bars, and 4-frame sequence previews.
- **Inference & Weight Loading Integration:** Preserved the exact `DeepfakeDetector` forward pass and preprocessing pipeline while supporting seamless local checkpoint detection (`deepfake_detector_best.pth`) with automatic fallback download from Hugging Face Hub (`resolve_model_path`).
- **Dependency Minimization ([requirements.txt](requirements.txt)):** Audited imports and reduced `requirements.txt` from 13 packages (including unused notebook/plotting dependencies) down to the 6 core runtime packages required by the application.
- **Repository Hygiene ([.gitignore](.gitignore)):** Expanded exclusion rules for virtual environments (`.venv/`), Python caches (`__pycache__/`), `.env` files, `kaggle.json`, notebook checkpoints, model checkpoints (`*.pth`, `*.pt`, `*.onnx`, `*.bin`, `*.safetensors`), and dataset/array files (`deepfake_data/`, `processed_sequences/`, `*.npy`, `*.npz`, `*.zip`).
- **Documentation & Local Verification ([README.md](README.md)):** Consolidated fragmented/draft documentation into a single structured README and verified Python 3.11 virtual environment setup, Streamlit startup, checkpoint loading, and video inference on Windows.

---

## Technical Architecture and Workflow

The inference pipeline (`DeepfakeDetector` in [app.py](app.py)) processes an uploaded clip through four stages:

```text
Uploaded Video (.mp4/.avi/.mov/.mkv)
   │
   ▼
OpenCV Frame Extraction (first 150 frames, BGR → RGB, resize 112×112, pad if <150)
   │  Tensor shape: (1, 150, 3, 112, 112), scaled to [0, 1]
   ▼
Spatial Encoder: ResNeXt-50 32×4d (final FC removed)
   │  Per-frame embeddings: (1, 150, 2048)
   ▼
Temporal Encoder: 1-layer LSTM (input=2048, hidden=2048, batch_first=True)
   │  Sequence output: (1, 150, 2048)
   ▼
Classifier Head: AdaptiveAvgPool1d(1) → Dropout(0.4) → LeakyReLU → Linear(2048, 2)
   │
   ▼
Softmax Scores → Real / Fake Prediction + 4 Sampled Frames
```

1. **Frame Extraction & Preprocessing (`extract_frames`):** Decodes up to the first `150` consecutive frames via `cv2.VideoCapture`, resizes each frame to `112 × 112`, converts BGR to RGB, repeats the final frame if fewer than `150` frames are decoded, and normalizes pixel values to `[0, 1]`.
2. **Spatial Feature Extraction:** Reshapes `(B, 150, 3, 112, 112)` into `(B × 150, 3, 112, 112)` and passes frames through `torchvision.models.resnext50_32x4d` (without its final linear layer) to obtain `2,048`-dimensional frame features.
3. **Temporal Modeling:** Feeds the ordered `(B, 150, 2048)` sequence into a single-layer `torch.nn.LSTM` with hidden size `2,048`.
4. **Classification:** Aggregates temporal outputs with `AdaptiveAvgPool1d(1)`, applies `Dropout(0.4)` and `LeakyReLU`, and projects to 2 logits (`0 = Real`, `1 = Fake`) via `Linear(2048, 2)`. Softmax is computed at inference time for display.

---

## Technologies Used

- **Language:** Python 3.11
- **Deep Learning:** PyTorch (`torch==2.2.1`), TorchVision (`torchvision==0.17.1`)
- **Video & Numerical Processing:** OpenCV (`opencv-python-headless==4.9.0.80`), NumPy (`numpy==1.26.0`)
- **Web Interface:** Streamlit (`streamlit==1.44.1`)
- **Model Hosting Client:** Hugging Face Hub (`huggingface_hub>=0.26,<2`)

---

## Project Structure

```text
AI_Fake_vedio_detection/
├── .streamlit/
│   └── config.toml                        # Streamlit theme and 200 MB upload size limit
├── .gitignore                             # Excludes .venv, caches, checkpoints, datasets, and secrets
├── Deepfake_Detection_Development.ipynb   # Original Colab data preparation, training, and evaluation notebook
├── LICENSE.txt                            # MIT License (Copyright (c) 2026 Vinay Yadav)
├── README.md                              # Project documentation
├── app.py                                 # Single-page Streamlit UI and inference pipeline
└── requirements.txt                       # Core application dependencies
```

---

## Installation and Execution Instructions

### Prerequisites
- **Python 3.11**
- Internet access on first inference run to download `deepfake_detector_best.pth` (~216 MB) from Hugging Face Hub (unless a local copy is placed next to [app.py](app.py))

### Windows (PowerShell)

```powershell
git clone https://github.com/nandhanask26-sketch/AI_Fake_vedio_detection.git
cd AI_Fake_vedio_detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### macOS / Linux

```bash
git clone https://github.com/nandhanask26-sketch/AI_Fake_vedio_detection.git
cd AI_Fake_vedio_detection
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Using the Application
1. Open `http://localhost:8501` in a browser.
2. Upload a video clip (`.mp4`, `.avi`, `.mov`, or `.mkv`, up to 200 MB).
3. Click **Analyze Video**. On first run, `resolve_model_path()` downloads `deepfake_detector_best.pth` from [`VinayYadav2004/deepfake-detector`](https://huggingface.co/VinayYadav2004/deepfake-detector) into the Hugging Face cache (or loads a local `deepfake_detector_best.pth` if present in the project root).
4. Review the **Real** / **Fake** prediction, relative confidence bars, processing time, compute device, and 4 evenly spaced frames from the 150-frame window.

---

## Model Performance and Evaluation Methodology

*(The training and validation metrics below are from the original training run documented in [Deepfake_Detection_Development.ipynb](Deepfake_Detection_Development.ipynb); the model was not retrained in this repository.)*

- **Dataset & Split:** `1,200` balanced clips (`600` Real, `600` Fake; random seed `42`) sampled from the DFDC-derived [DeepFake Detection Cropped Dataset on Kaggle](https://www.kaggle.com/datasets/ucimachinelearning/deep-fake-detection-cropped-dataset), split 80/20 via stratified sampling into `960` training clips (`480` Real / `480` Fake) and `240` validation clips (`120` Real / `120` Fake).
- **Training Configuration:** `10` epochs in Google Colab (Tesla T4 GPU), `CrossEntropyLoss`, `Adam(lr=1e-5, weight_decay=1e-3)`, batch size `2`, saving the checkpoint with the highest validation accuracy (achieved at epoch 9).
- **Reported Validation Split Metrics (240 clips):**

| Metric | Reported Result |
| --- | ---: |
| Accuracy | 83.33% |
| ROC AUC | 90.34% |
| Fake Precision | 82.26% |
| Fake Recall | 85.00% |
| Fake F1-score | 83.61% |

- **Validation Confusion Matrix:** `98` True Real, `22` False Fake (Real misclassified as Fake), `18` False Real (Fake misclassified as Real), `102` True Fake.
- **Methodology Caveat:** The 240-video validation split was used both to select the best checkpoint and to compute these metrics, so they represent validation-split performance rather than an independent out-of-distribution benchmark.

---

## Limitations and Responsible Use

- **Face-Cropped Input Assumption:** The pretrained checkpoint was trained on DFDC-derived face-cropped clips (`112 × 112`). The application does **not** perform automatic face detection or cropping on uncropped, full-scene videos.
- **Fixed Temporal Window:** Only the first `150` decoded frames are analyzed; later frames are ignored, and shorter clips are padded by repeating the last readable frame.
- **Domain Generalization:** Performance on unseen datasets, newer generative manipulation techniques, heavy compression, low lighting, or extreme head poses has not been established.
- **Uncalibrated Scores:** Displayed softmax outputs indicate relative class scores rather than calibrated probabilities.
- **Non-Forensic Use:** Predictions are experimental signals and must not be used as standalone proof of media authenticity or manipulation.

---

## Acknowledgments and License Information

- **Original Project Attribution:** Adapted from [Vinay04yadav/Deepfake_Detection](https://github.com/Vinay04yadav/Deepfake_Detection). The `DeepfakeDetector` architecture, frame preprocessing logic, Colab training notebook ([Deepfake_Detection_Development.ipynb](Deepfake_Detection_Development.ipynb)), pretrained checkpoint ([`VinayYadav2004/deepfake-detector`](https://huggingface.co/VinayYadav2004/deepfake-detector)), and reported validation metrics originate from that project.
- **License:** The source code is licensed under the MIT License — see [LICENSE.txt](LICENSE.txt) (`Copyright (c) 2026 Vinay Yadav`). The pretrained checkpoint (`deepfake_detector_best.pth`) and third-party datasets remain subject to their respective rights and terms.

---

## Maintainer

- **Name:** Nandhana S K
- **GitHub:** [https://github.com/nandhanask26-sketch](https://github.com/nandhanask26-sketch)
- **Project Repository:** [https://github.com/nandhanask26-sketch/AI_Fake_vedio_detection](https://github.com/nandhanask26-sketch/AI_Fake_vedio_detection)
- **Education:** B.Tech Artificial Intelligence and Data Science, Chennai Institute of Technology (Expected Graduation: 2028)
