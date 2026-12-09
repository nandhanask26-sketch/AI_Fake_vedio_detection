# AI Deepfake Video Detection

A single-page Streamlit web application for classifying face-cropped video clips as **Real** or **Fake** using a pretrained **ResNeXt-50 + LSTM** deep learning pipeline in PyTorch.

---

## Problem Statement

Synthetically manipulated videos (deepfakes) can introduce subtle spatial artifacts within individual frames as well as temporal inconsistencies across consecutive frames. Detecting whether a video clip is authentic or manipulated requires analyzing both frame-level visual cues and how those visual representations evolve over time, while presenting predictions through an accessible interface that communicates confidence scores and model limitations clearly.

---

## Key Features

- Single-page Streamlit interface for uploading and analyzing `.mp4`, `.avi`, `.mov`, and `.mkv` video clips.
- End-to-end spatial-temporal video classification using a pretrained ResNeXt-50 feature extractor and LSTM sequence model.
- Displays the predicted label (`Real` or `Fake`), class confidence scores, processing time, compute device (`CPU` or `CUDA`), and 4 sampled frames from the analyzed sequence.
- Automatic model checkpoint download from Hugging Face Hub on first run, with support for a local checkpoint file.

---

## Model Architecture and Working Methodology

The inference pipeline (`DeepfakeDetector` in [app.py](app.py)) processes each uploaded video through the following stages:

1. **Frame Extraction & Preprocessing (`extract_frames`):**
   - Reads up to the first `150` consecutive frames using OpenCV (`cv2.VideoCapture`).
   - Resizes each frame to `112 × 112` pixels and converts color channels from BGR to RGB.
   - Pads clips shorter than `150` frames by repeating the last readable frame.
   - Scales pixel values to `[0, 1]` and formats the input tensor as `(batch, 150, 3, 112, 112)`.
2. **Spatial Feature Extraction:**
   - Uses `torchvision.models.resnext50_32x4d` (initialized with ImageNet-1K V2 pretrained weights during training) with its final fully connected layer removed, extracting a `2048`-dimensional feature vector per frame (`(batch, 150, 2048)`).
3. **Temporal Sequence Modeling:**
   - Passes the ordered `150`-frame feature sequence through a single-layer `torch.nn.LSTM` (`input_size=2048`, `hidden_size=2048`, `num_layers=1`, `batch_first=True`).
4. **Classification Head:**
   - Applies `AdaptiveAvgPool1d(1)` across the time dimension, followed by `Dropout(0.4)`, `LeakyReLU`, and `Linear(2048, 2)` (`0 = Real`, `1 = Fake`).
   - Softmax is applied at inference time to compute relative class confidence scores.

### Original Training & Reported Validation Metrics

In the original development notebook ([Deepfake_Detection_Development.ipynb](Deepfake_Detection_Development.ipynb)):
- **Training data:** A balanced subset of `1,200` clips (`600` Real, `600` Fake; random seed `42`) from the DFDC-derived [DeepFake Detection Cropped Dataset on Kaggle](https://www.kaggle.com/datasets/ucimachinelearning/deep-fake-detection-cropped-dataset), split 80/20 into `960` training (`480` Real / `480` Fake) and `240` validation (`120` Real / `120` Fake) clips.
- **Training procedure:** `10` epochs in Google Colab (Tesla T4 GPU) with cross-entropy loss, Adam (`lr=1e-5`, `weight_decay=1e-3`), and batch size `2`, retaining the checkpoint with the highest validation accuracy.
- **Reported metrics on the 240-video validation split:**

| Metric | Reported Result |
| --- | ---: |
| Accuracy | 83.33% |
| ROC AUC | 90.34% |
| Fake Precision | 82.26% |
| Fake Recall | 85.00% |
| Fake F1-score | 83.61% |

Confusion matrix on the same 240-video validation split: `98` Real predicted Real, `22` Real predicted Fake; `18` Fake predicted Real, `102` Fake predicted Fake. Because this split was used both to select the best checkpoint and to compute these metrics, treat them as split-specific results rather than an independent estimate of real-world generalization.

---

## Technologies Used

- **Language:** Python 3.11
- **Deep Learning:** PyTorch (`torch==2.2.1`), TorchVision (`torchvision==0.17.1`)
- **Video & Numerical Processing:** OpenCV (`opencv-python-headless==4.9.0.80`), NumPy (`numpy==1.26.0`)
- **Web Interface:** Streamlit (`streamlit==1.44.1`)
- **Model Weight Retrieval:** Hugging Face Hub (`huggingface_hub`)

---

## Project Structure

```text
ai-deepfake-video-detection/
├── .streamlit/
│   └── config.toml                        # Streamlit theme and 200 MB upload limit
├── .gitignore                             # Excludes .venv, cache, checkpoints, datasets, and secrets
├── Deepfake_Detection_Development.ipynb   # Original data preparation, training, and evaluation notebook
├── LICENSE.txt                            # Original MIT License
├── README.md                              # Project documentation
├── app.py                                 # Streamlit application and inference pipeline
└── requirements.txt                       # Application Python dependencies
```

---

## Installation Instructions

### Prerequisites

- Python 3.11
- Internet connection on first run to download the model checkpoint from Hugging Face (unless placed locally)

### Setup on Windows (PowerShell)

```powershell
git clone https://github.com/nandhanask26-sketch/ai-deepfake-video-detection.git
cd ai-deepfake-video-detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Setup on macOS / Linux

```bash
git clone https://github.com/nandhanask26-sketch/ai-deepfake-video-detection.git
cd ai-deepfake-video-detection
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## How to Run the Application

On Windows (PowerShell), activate the virtual environment and start Streamlit:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

On macOS / Linux:

```bash
source .venv/bin/activate
python -m streamlit run app.py
```

Streamlit will start a local server at `http://localhost:8501`.

---

## How to Use the Application

1. Open `http://localhost:8501` in your browser.
2. Upload a video clip (`.mp4`, `.avi`, `.mov`, or `.mkv`, up to 200 MB).
3. Click **Analyze Video**.
4. Inspect the **Real** or **Fake** prediction, class confidence bars, processing time, compute device (`CPU` or `CUDA`), and the 4 sampled frames from the analyzed 150-frame window.

---

## Model Weights and Download Instructions

Model checkpoints (`*.pth`) are excluded from Git via [.gitignore](.gitignore).

- **Automatic download (default):** On the first **Analyze Video** request, `resolve_model_path()` in [app.py](app.py) downloads `deepfake_detector_best.pth` (~216 MB) from the public Hugging Face repository [`VinayYadav2004/deepfake-detector`](https://huggingface.co/VinayYadav2004/deepfake-detector) into your local Hugging Face cache.
- **Manual placement (optional):** Download `deepfake_detector_best.pth` from [`VinayYadav2004/deepfake-detector`](https://huggingface.co/VinayYadav2004/deepfake-detector) and place it in the project root directory next to [app.py](app.py).

---

## Limitations and Responsible Use

- **Face-cropped input assumption:** The pretrained weights were trained on DFDC-derived face-cropped video clips (`112 × 112`). The application does not perform face detection or cropping on uncropped, full-scene footage.
- **Fixed frame window:** Only the first `150` decoded frames are analyzed; later frames are ignored, and shorter clips are padded by repeating the last frame.
- **Generalization & artifacts:** Performance on other datasets, newer manipulation methods, or varying video compression, lighting, pose, and image quality has not been established.
- **Relative confidence scores:** Softmax outputs reflect relative class scores rather than calibrated probabilities.
- **Experimental use only:** Predictions are not forensic proof and should not be used as the sole basis for authenticity or moderation decisions.

---

## Original Project Attribution and License

- **Original Implementation:** Adapted from the open-source [Deepfake_Detection](https://github.com/Vinay04yadav/Deepfake_Detection) repository. The `DeepfakeDetector` ResNeXt-50 + LSTM architecture, frame extraction logic, Colab training notebook ([Deepfake_Detection_Development.ipynb](Deepfake_Detection_Development.ipynb)), pretrained checkpoint (`deepfake_detector_best.pth`), and reported validation metrics originate from that project.
- **License:** The source code is distributed under the MIT License — see [LICENSE.txt](LICENSE.txt) (`Copyright (c) 2026 Vinay Yadav`). Model weights and third-party datasets remain subject to their respective rights and terms.

---

## Maintainer & Contributions

- **Maintainer:** Nandhana S K
- **GitHub:** [https://github.com/nandhanask26-sketch](https://github.com/nandhanask26-sketch)
- **Education:** B.Tech Artificial Intelligence and Data Science, Chennai Institute of Technology (Expected Graduation: 2028)

### Maintenance & Engineering Changes Made in This Repository

While preserving the original model architecture, weights, and inference behavior unchanged, the following maintenance and engineering improvements were made on top of the original repository:

- **Streamlined Streamlit UI ([app.py](app.py)):** Replaced the multi-page research showcase with a focused single-page video detection interface featuring upload validation, device reporting, confidence progress bars, processing time, and sampled frame previews.
- **Minimal Runtime Dependencies ([requirements.txt](requirements.txt)):** Trimmed unused notebook/plotting dependencies (`scikit-learn`, `matplotlib`, `seaborn`, `tqdm`, `kaggle`, `typing_extensions`, `six`) so `requirements.txt` contains only the 6 packages needed to run the application.
- **Consolidated Documentation ([README.md](README.md)):** Merged technical model details, validation metrics, limitations, and setup instructions into a single `README.md` and removed the redundant `MODEL_CARD_DRAFT.md`.
- **Repository Hygiene ([.gitignore](.gitignore)):** Expanded ignore rules to exclude `.env`, `kaggle.json`, `.ipynb_checkpoints/`, datasets/arrays (`deepfake_data/`, `processed_sequences/`, `*.npy`, `*.npz`, `*.zip`), model checkpoints (`*.pth`, `*.pt`, `*.onnx`, `*.bin`, `*.safetensors`), and logs.
- **Local Environment Verification:** Verified Python 3.11 virtual environment setup, Streamlit startup, and end-to-end video inference on Windows.
