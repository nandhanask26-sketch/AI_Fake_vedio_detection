# AI Deepfake Video Detection

**Maintainer:** Nandhana S K ([nandhanask26-sketch](https://github.com/nandhanask26-sketch))  
**Repository:** [https://github.com/nandhanask26-sketch/AI_Fake_vedio_detection](https://github.com/nandhanask26-sketch/AI_Fake_vedio_detection)

---

## Project Overview

AI Deepfake Video Detection is a PyTorch and Streamlit web application for classifying face-cropped video clips as **Real** or **Fake**. It pairs a pretrained **ResNeXt-50** spatial feature extractor with a temporal **LSTM** sequence model to evaluate visual consistency across video frames and present predictions, relative confidence scores, latency, and sampled frames in a single-page interface.

---

## Problem Statement

Deepfake manipulation techniques often introduce subtle spatial artifacts inside individual frames as well as temporal inconsistencies across consecutive frames. Inspecting isolated frames alone can miss motion or flicker artifacts, while running deep spatiotemporal models requires a lightweight, reproducible interface that handles video decoding, model loading, and clear reporting of model limitations.

---

## Technology Stack

- **Language:** Python 3.11
- **Deep Learning:** PyTorch (`torch==2.2.1`), TorchVision (`torchvision==0.17.1`)
- **Video & Array Processing:** OpenCV (`opencv-python-headless==4.9.0.80`), NumPy (`numpy==1.26.0`)
- **Web Interface:** Streamlit (`streamlit==1.44.1`)
- **Model Hosting Client:** Hugging Face Hub (`huggingface_hub>=0.26,<2`)

---

## Architecture

The classifier (`DeepfakeDetector` in [app.py](app.py)) combines per-frame spatial encoding with sequence modeling:

```text
Input Video (.mp4 / .avi / .mov / .mkv)
   │
   ▼
OpenCV Frame Extraction (first 150 frames, BGR → RGB, 112×112, last-frame padding if <150)
   │  Tensor shape: (B, 150, 3, 112, 112), scaled to [0, 1]
   ▼
Spatial Feature Extractor: ResNeXt-50 32×4d (classifier FC removed)
   │  Frame embeddings: (B, 150, 2048)
   ▼
Temporal Sequence Model: 1-layer LSTM (input_size=2048, hidden_size=2048, batch_first=True)
   │  Sequence output: (B, 150, 2048)
   ▼
Classifier Head: AdaptiveAvgPool1d(1) → Dropout(0.4) → LeakyReLU → Linear(2048, 2)
   │
   ▼
Softmax Scores → Real / Fake Prediction + 4 Sampled Frames
```

---

## Implementation Details

### Core Modules & Repository Structure

```text
AI_Fake_vedio_detection/
├── .streamlit/
│   └── config.toml                        # Streamlit theme and 200 MB upload limit
├── .gitignore                             # Excludes .venv, caches, checkpoints, datasets, and secrets
├── Deepfake_Detection_Development.ipynb   # Inherited Colab training and evaluation notebook
├── LICENSE.txt                            # MIT License (Copyright (c) 2026 Vinay Yadav)
├── README.md                              # Project documentation
├── app.py                                 # Single-page Streamlit UI and inference pipeline
└── requirements.txt                       # Core application runtime dependencies
```

### Key Code Components ([app.py](app.py))
- **`DeepfakeDetector(nn.Module)`:** Wraps `torchvision.models.resnext50_32x4d` (without its final linear layer) followed by a 1-layer `nn.LSTM` (`hidden_size=2048`), `nn.AdaptiveAvgPool1d(1)` across time, `nn.Dropout(0.4)`, `nn.LeakyReLU()`, and `nn.Linear(2048, 2)`.
- **`extract_frames(video_path, frame_count=150, img_size=(112, 112))`:** Reads up to `150` frames with `cv2.VideoCapture`, resizes each frame to `112 × 112`, converts BGR to RGB, and repeats the final frame for shorter clips.
- **`resolve_model_path()` & `load_model()`:** Loads a local `deepfake_detector_best.pth` if present next to [app.py](app.py); otherwise downloads it via `huggingface_hub.hf_hub_download()` and caches the loaded PyTorch model with `@st.cache_resource`.
- **`predict_video(video_path, model, device)`:** Scales frames to `[0, 1]`, runs inference under `torch.inference_mode()`, applies `torch.softmax`, and returns the predicted label (`0 = Real`, `1 = Fake`), class scores, and 4 evenly spaced frames.

### Maintainer Contributions (Nandhana S K)
While the `DeepfakeDetector` architecture, training notebook, pretrained checkpoint, and validation metrics originate from the upstream open-source project acknowledged below, my verified engineering and maintenance contributions in this repository include:
- **Streamlit UI Simplification ([app.py](app.py)):** Refactored the original multi-page prototype into a focused single-page video analysis interface with upload state tracking, temporary file cleanup, compute device display (`CPU`/`CUDA`), processing latency, confidence bars, and 4-frame sequence previews.
- **Runtime Dependency Minimization ([requirements.txt](requirements.txt)):** Audited runtime imports and reduced dependencies to the 6 core packages required by [app.py](app.py).
- **Repository & Notebook Cleanup:** Removed redundant draft documentation, stripped personal Colab session metadata and unnecessary widget/download outputs from [Deepfake_Detection_Development.ipynb](Deepfake_Detection_Development.ipynb), consolidated documentation into [README.md](README.md), and expanded [.gitignore](.gitignore) rules for environments, checkpoints, datasets, and secrets.
- **Local Verification:** Verified Python 3.11 environment setup, Streamlit startup, checkpoint retrieval, and end-to-end video inference on Windows.

---

## Installation Instructions

### Prerequisites
- **Python 3.11**
- Internet connection on first inference run to download `deepfake_detector_best.pth` (~216 MB) from Hugging Face Hub (unless placed locally beside [app.py](app.py))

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

---

## Application Workflow

1. Launch Streamlit and open `http://localhost:8501`.
2. Upload a face-cropped video clip (`.mp4`, `.avi`, `.mov`, or `.mkv`, up to 200 MB).
3. Click **Analyze Video**.
   - `resolve_model_path()` loads a local `deepfake_detector_best.pth` if available, or downloads it from [`VinayYadav2004/deepfake-detector`](https://huggingface.co/VinayYadav2004/deepfake-detector) into the Hugging Face cache.
   - `extract_frames()` decodes up to 150 frames (`112 × 112` RGB) and writes/cleans up a temporary clip safely.
   - `predict_video()` runs `DeepfakeDetector` on `CUDA` (if available) or `CPU`.
4. View the predicted class (`Real` or `Fake`), relative softmax confidence scores, processing time, compute device, and 4 sampled frames from the analyzed sequence.

---

## Model Evaluation

*(Metrics below are from the original training run documented in [Deepfake_Detection_Development.ipynb](Deepfake_Detection_Development.ipynb); the model was not retrained or independently benchmarked in this repository.)*

- **Dataset & Split:** `1,200` balanced clips (`600` Real, `600` Fake; seed `42`) sampled from the DFDC-derived [DeepFake Detection Cropped Dataset on Kaggle](https://www.kaggle.com/datasets/ucimachinelearning/deep-fake-detection-cropped-dataset), split 80/20 via stratified sampling into `960` training (`480` Real / `480` Fake) and `240` validation (`120` Real / `120` Fake) clips.
- **Training Setup:** `10` epochs in Google Colab (Tesla T4 GPU), `CrossEntropyLoss`, `Adam(lr=1e-5, weight_decay=1e-3)`, batch size `2`, saving the checkpoint with highest validation accuracy (Epoch 9).
- **Reported Validation Split Metrics (240 clips):**

| Metric | Reported Result |
| --- | ---: |
| Accuracy | 83.33% |
| ROC AUC | 90.34% |
| Fake Precision | 82.26% |
| Fake Recall | 85.00% |
| Fake F1-score | 83.61% |

- **Validation Confusion Matrix:** `98` True Real, `22` Real predicted Fake, `18` Fake predicted Real, `102` True Fake.
- **Evaluation Caveat:** Because this 240-video split was used both for checkpoint selection and metric calculation, treat these numbers as split-specific results rather than an independent generalization guarantee.

### Limitations and Responsible Use
- **No Built-in Face Detector:** Expects face-cropped clips (`112 × 112`); uncropped full-scene footage is resized directly without locating or cropping faces.
- **Fixed Window:** Analyzes only the first `150` frames (padding shorter clips by repeating the final frame).
- **Uncalibrated Outputs:** Softmax values are relative class scores, not calibrated probabilities, and predictions are experimental signals rather than forensic proof.

---

## Future Enhancements

- Integrate automated face detection and alignment (e.g., MTCNN) so uncropped in-the-wild videos can be preprocessed before classification.
- Modularize model definition, preprocessing, training, and inference into separate Python packages (`model.py`, `preprocess.py`, `train.py`) alongside unit tests.
- Support configurable frame sampling strategies (such as uniform stride sampling across the full clip instead of only the first 150 frames) and ImageNet mean/std normalization.
- Train and evaluate on multiple cross-dataset deepfake benchmarks to measure out-of-distribution generalization and calibrate confidence scores.

---

## Acknowledgments and License

- **Original Project Attribution:** Adapted from the open-source [Deepfake_Detection](https://github.com/Vinay04yadav/Deepfake_Detection) repository. The `DeepfakeDetector` architecture, frame preprocessing logic, training notebook ([Deepfake_Detection_Development.ipynb](Deepfake_Detection_Development.ipynb)), pretrained checkpoint ([`VinayYadav2004/deepfake-detector`](https://huggingface.co/VinayYadav2004/deepfake-detector)), and reported validation metrics originate from that project.
- **License:** The source code is licensed under the MIT License — see [LICENSE.txt](LICENSE.txt) (`Copyright (c) 2026 Vinay Yadav`). Model weights (`deepfake_detector_best.pth`) and third-party datasets remain subject to their respective rights and terms.
