# Automatic Road Edge Detection from Aerial Imagery
### GNU Octave + Local Hugging Face Deep Learning

A four-stage academic pipeline that detects road boundaries in aerial/satellite
images using local deep-learning segmentation (HuggingFace Transformers) with a
classical multi-feature fallback.  The entire system runs on **GNU Octave** — no
MATLAB licence required.

---

## Pipeline Overview

```
Input image
    │
    ▼
┌──────────────────────────────────────────────┐
│  Stage 1 – Preprocessing  (preprocessImage)  │
│  RGB → grayscale, histogram equalisation,    │
│  Gaussian smoothing (σ = 2)                  │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│  Stage 2 – Road Segmentation                 │
│  Primary  : local HF SegFormer / Mask2Former │
│  Fallback : Classical V2 (HSV + texture LBP) │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│  Stage 3 – Edge Detection  (detectRoadEdges) │
│  Canny (adaptive thresholds) + skeletonise   │
└──────────────────┬───────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────┐
│  Stage 4 – Evaluation  (evaluateMetrics)     │
│  Precision · Recall · F1 · IoU · BF1         │
└──────────────────────────────────────────────┘
                   │
                   ▼
           output/ (overlays, PR curve, heatmap)
```

---

## Repository Structure

```
road_edge_detection.m          Main orchestrator — entry point
preprocessImage.m              Stage 1: grayscale, equalisation, smoothing
segmentRoadMaskHuggingFace.m   Stage 2a: local HF inference (primary)
segmentRoadMaskImprovedV2.m    Stage 2b: classical V2 fallback
segmentRoadMaskDual.m          Compatibility shim (delegates to HF path)
detectRoadEdges.m              Stage 3: Canny + skeletonisation
evaluateMetrics.m              Stage 4: pixel + boundary metrics
compareMetrics.m               Wilcoxon signed-rank metric comparison utility
segment_transformers.py        HF inference subprocess (one image)
segment_transformers_server.py Persistent HF server (model loaded once)
start_hf_server.sh             Shell helper to start/monitor the HF server
requirements.txt               Python package requirements
Makefile                       Compile project_report.tex → PDF
project_report.tex             Academic project report (LaTeX source)
project_report.bib             Bibliography
dataset/
  images/                      Input aerial images (PNG / JPG / TIF)
  gt/                          Ground-truth binary road masks (same filenames)
output/                        Generated results (gitignored)
.devcontainer/                 Dev Container for VS Code / GitHub Codespaces
.vscode/                       VS Code tasks and launch configurations
```

---

## Requirements

### GNU Octave

| Package | Purpose |
|---------|---------|
| `octave` ≥ 8.x | Runtime |
| `octave-image` | Image processing functions |
| `octave-statistics` | Statistical functions (`prctile`, `signrank`, …) |

```bash
# Ubuntu / Debian
sudo apt-get install -y octave octave-image octave-statistics
```

### Python 3 (for HF inference)

```bash
pip install -r requirements.txt
```

> **First run**: the selected model (~300–600 MB) is downloaded automatically
> to `~/.cache/huggingface/hub/` and reused on every subsequent run.

---

## Quickstart

### 1 — Clone and install dependencies

```bash
git clone <repo-url>
cd matlabautomaticroadextraction
pip install -r requirements.txt        # Python / HF dependencies
```

### 2 — (Optional) Add your dataset

Place images in `dataset/images/` and matching ground-truth masks in
`dataset/gt/` (same filename, binary PNG).  
If no dataset is found the pipeline auto-generates 10 synthetic demo images.

### 3 — Run the pipeline

```bash
octave --no-gui road_edge_detection.m
```

Results are saved to `output/`:

| File | Description |
|------|-------------|
| `<name>_overlay.png` | Detected edges overlaid on the original image |
| `precision_recall_curve.png` | PR curve across threshold sweep |
| `metric_heatmap.png` | Per-pixel TP/FP/FN/TN classification map |

---

## Faster Batch Processing (Persistent HF Server)

The default mode launches a new Python process per image, which reloads the
model each time.  For faster batch runs, start the persistent server first:

```bash
# Terminal 1 — start server (model loads once, ~30–60 s on first run)
./start_hf_server.sh

# Terminal 2 — run pipeline (each image is now ~2–5× faster)
octave --no-gui road_edge_detection.m
```

Stop the server when done:

```bash
kill $(cat hf_server.pid)
```

---

## Configuration

All tunable parameters are in **Section 1** of `road_edge_detection.m`:

```matlab
% ── Segmentation ──────────────────────────────────────────────────────────
% Local HF model key (model downloaded on first run, cached thereafter):
%   'segformer-b5-ade'        fastest, good for aerial imagery
%   'mask2former-ade'         highest quality, slower
%   'segformer-b0-cityscapes' road-specific, street-view trained
segParams.modelKey  = 'segformer-b5-ade';
segParams.minArea   = 150;    % min road-region area (px) to keep
segParams.closeRadius = 2;    % morphological closing radius (px)

% ── Edge detection ────────────────────────────────────────────────────────
edgeParams.sigma      = 1.2;
edgeParams.lowThresh  = 0.08;
edgeParams.highThresh = 0.20;

% ── Evaluation ────────────────────────────────────────────────────────────
bfRadius      = 3;      % boundary-F1 tolerance radius (px)
inferenceOnly = false;  % set true when no ground-truth masks are available
showHeatmap   = true;   % generate per-pixel heatmap figure
```

---

## Dev Container (VS Code / GitHub Codespaces)

Open the repository in VS Code and select **"Reopen in Container"**.  
`.devcontainer/setup.sh` automatically installs:

- GNU Octave + image/statistics/signal packages  
- Python 3 + all packages from `requirements.txt`  
- TeXLive (for report compilation)

After the container is ready, use **Terminal → Run Task** (`Ctrl+Shift+B`) to:

| Task | Action |
|------|--------|
| **Run Pipeline (Octave)** | Run the full detection pipeline |
| **Start HF Inference Server** | Start persistent model server |
| **Compile LaTeX Report** | Build `project_report.pdf` |
| **Install Python Dependencies** | Re-run `pip install -r requirements.txt` |

---

## Performance

Typical results on the provided Kaggle road-segmentation dataset:

| Metric | Mean | Median |
|--------|------|--------|
| Precision | 0.60 | 0.65 |
| Recall | 0.48 | 0.46 |
| F1-Score | 0.53 | 0.54 |
| IoU | 0.36 | 0.37 |
| BF1 | 0.32 | 0.33 |

Acceptance thresholds: F1 ∈ [0.48, 0.70] · IoU > 0.32 · BF1 within 25 % of IoU.

---

## Dataset

This project uses the [Road Segmentation Data](https://www.kaggle.com/datasets/rajsahu2004/road-segmentation-data) dataset from Kaggle.

- Place images in `dataset/images/`
- Place binary ground-truth masks (same filenames) in `dataset/gt/`

---

## License

For educational and research purposes.

## Acknowledgements

- Dataset: [rajsahu2004/road-segmentation-data](https://www.kaggle.com/datasets/rajsahu2004/road-segmentation-data) (Kaggle)  
- Segmentation models: [NVIDIA SegFormer](https://huggingface.co/nvidia/segformer-b5-finetuned-ade-640-640), [Meta Mask2Former](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic) via HuggingFace Transformers  
- Runtime: [GNU Octave](https://octave.org/)

