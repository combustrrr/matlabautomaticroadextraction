# Automatic Road Edge Detection from Aerial Imagery
### GNU Octave — Soft Computing + Deep Learning

A four-stage academic pipeline for road boundary detection in aerial/satellite
imagery.  Stage 2 (segmentation) can be driven by one of three **Soft Computing**
techniques or by a local deep-learning model, all running on **GNU Octave** — no
MATLAB licence required.

## Attribution and scope

This is a student/team research project. The team's implementation covers
the project-specific pipeline integration, preprocessing, classical edge
detection, soft-computing segmentation, optional deep-learning integration,
ensemble logic, automation, and pixel/boundary evaluation workflow. The
external dataset, pretrained models, and runtime below are not original work by
the team and are credited separately. See [CREDITS.md](CREDITS.md) for
contributors, research references, dependencies, and third-party terms.

- **Dataset:** [Road Segmentation Data](https://www.kaggle.com/datasets/rajsahu2004/road-segmentation-data) on Kaggle. It is not bundled in this repository.
- **Pretrained models:** [NVIDIA SegFormer](https://huggingface.co/nvidia/segformer-b5-finetuned-ade-640-640) and [Meta Mask2Former](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic), accessed through Hugging Face Transformers.
- **Runtime:** [GNU Octave](https://octave.org/).

Reported metrics are project-specific results on the referenced dataset; they
are not claims about the external models, dataset, or a production road-mapping
system. See [Dataset](#dataset), [Acknowledgements](#acknowledgements), and
[LICENSE](LICENSE) for the reuse boundaries.

---

## Pipeline Overview

```
Input image
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Stage 1 – Preprocessing  (preprocessImage.m)        │
│  RGB → grayscale, histogram equalisation,             │
│  Gaussian smoothing (σ = 2)                           │
└──────────────────┬───────────────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────────────┐
│  Stage 2 – Road Segmentation                          │
│  ┌─────────────────────────────────────────────────┐ │
│  │  Soft Computing pipeline  (useSoftComputing=true)│ │
│  │  'fuzzy'    — Mamdani Fuzzy Inference System     │ │
│  │  'nn'       — MLP backprop (6→12→8→1)            │ │
│  │  'ga'       — Genetic Algorithm weight optimiser │ │
│  │  'ensemble' — Majority vote (fuzzy+nn+ga)        │ │
│  └─────────────────────────────────────────────────┘ │
│  ┌─────────────────────────────────────────────────┐ │
│  │  Deep Learning pipeline   (useSoftComputing=false│ │
│  │  Primary  : local HF SegFormer / Mask2Former     │ │
│  │  Fallback : Classical V2 (HSV + texture + LBP)  │ │
│  └─────────────────────────────────────────────────┘ │
└──────────────────┬───────────────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────────────┐
│  Stage 3 – Edge Detection  (detectRoadEdges.m)        │
│  Canny (adaptive thresholds) + skeletonise            │
└──────────────────┬───────────────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────────────┐
│  Stage 4 – Evaluation  (evaluateMetrics.m)            │
│  Precision · Recall · F1 · IoU · BF1                  │
└──────────────────────────────────────────────────────┘
                   │
                   ▼
           output/ (overlays, PR curve, heatmap)
```

---

## Repository Structure

```
road_edge_detection.m          Main orchestrator — entry point
preprocessImage.m              Stage 1: grayscale, equalisation, smoothing

── Soft Computing (Stage 2) ─────────────────────────────────────────────────
extractRoadFeatures.m          Shared 6-feature extractor (all SC methods)
fuzzyRoadSegment.m             Mamdani FIS: fuzzify → infer (9 rules) → defuzz
nnRoadClassifier.m             MLP (6→12→8→1) trained via backpropagation
gaOptimizeWeights.m            GA: chromosome [w1..w6, threshold], F1 fitness
segmentRoadMaskSC.m            SC dispatcher: fuzzy | nn | ga | ensemble

── Deep Learning (Stage 2 fallback) ─────────────────────────────────────────
segmentRoadMaskHuggingFace.m   Local HF inference (primary)
segmentRoadMaskImprovedV2.m    Classical V2 fallback (HSV + LBP + gradient)
segmentRoadMaskDual.m          Compatibility shim

── Stages 3 & 4 ─────────────────────────────────────────────────────────────
detectRoadEdges.m              Canny + skeletonisation
evaluateMetrics.m              Pixel + boundary metrics (P, R, F1, IoU, BF1)
compareMetrics.m               Wilcoxon signed-rank statistical comparison

── Python inference scripts ─────────────────────────────────────────────────
segment_transformers.py        HF subprocess (one image per call)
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

### Soft Computing (SC) configuration

```matlab
% ── Soft Computing (Stage 2) ──────────────────────────────────────────────
% Enable SC pipeline and choose method:
segParams.useSoftComputing = true;   % true = SC | false = HuggingFace DL
segParams.scMethod = 'fuzzy';        % 'fuzzy' | 'nn' | 'ga' | 'ensemble'
```

---

## Soft Computing Methods

This project is an extension for the **Soft Computing** academic module,
adding three SC techniques to Stage 2 of the pipeline alongside the
original Deep Learning approach.

### 1 — Fuzzy Logic (`fuzzyRoadSegment.m`)

Implements a **Mamdani Fuzzy Inference System** operating on 6 image features.

| Step | Operation | Detail |
|------|-----------|--------|
| Fuzzification | `trapmf` / `trimf` | LOW / MEDIUM / HIGH sets per feature |
| Rule evaluation | AND = min, OR = max | 9 expert rules (road knowledge) |
| Implication | Mamdani clip | α clips the output MF |
| Aggregation | MAX | Union of all rule outputs |
| Defuzzification | Centroid | `score = Σ(y·μ(y)) / Σμ(y)` |

Example rules:
```
R1: IF satScore IS HIGH AND textureScore IS HIGH          → road IS HIGH
R2: IF satScore IS HIGH AND textureScore IS HIGH AND lbpScore IS HIGH → road IS HIGH
R8: IF satScore IS LOW  OR  textureScore IS LOW            → road IS LOW
```

**Best for:** Explainability, no training data required.

---

### 2 — Neural Network (`nnRoadClassifier.m`)

A **Multi-Layer Perceptron (MLP)** trained per-image via backpropagation.

| Component | Detail |
|-----------|--------|
| Architecture | 6 → 12 → 8 → 1 |
| Hidden activations | tanh |
| Output activation | sigmoid → P(road) ∈ (0,1) |
| Loss | Binary cross-entropy |
| Optimiser | SGD with momentum (β = 0.9, η = 0.01) |
| Training data | GT mask (if available) or Classical V2 pseudo-labels |
| Training pixels | Up to 8 000 (balanced road / background) |

Backpropagation chain rule (layer notation 1→2→3):
```
dZ3 = A3 − Y                        (output error)
dW3 = (1/N) A2ᵀ dZ3
dZ2 = (dZ3 W3) ⊙ (1 − A2²)         (tanh derivative)
dZ1 = (dZ2 W2) ⊙ (1 − A1²)
```

**Best for:** Adaptive learning, generalises to image content.

---

### 3 — Genetic Algorithm (`gaOptimizeWeights.m`)

A **GA** evolves the 7-gene chromosome `[w1 w2 w3 w4 w5 w6 threshold]`
that maximises road detection quality.

| Parameter | Value |
|-----------|-------|
| Population | 20 |
| Generations | 30 |
| Selection | Tournament (k=3) |
| Crossover | Uniform (p=0.80) |
| Mutation | Gaussian σ=0.05 (p=0.15/gene) |
| Elitism | Top 2 preserved |
| Fitness (with GT) | F1 score on downsampled image |
| Fitness (no GT) | Bimodality Coefficient |

**Best for:** Automatic parameter tuning, no gradient needed.

---

### 4 — Ensemble (`'ensemble'` mode)

Runs all three methods and applies a **majority vote**:
```
roadMask = (fuzzy_mask + nn_mask + ga_mask) ≥ 2
```
Reduces individual method errors through diversity.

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

Typical results on the referenced Kaggle road-segmentation dataset:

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

This project uses the [Road Segmentation Data](https://www.kaggle.com/datasets/rajsahu2004/road-segmentation-data) dataset from Kaggle. The dataset is not bundled in this public repository; obtain it separately and follow its source terms.

- Place images in `dataset/images/`
- Place binary ground-truth masks (same filenames) in `dataset/gt/`

---

## License

The original project source code is released under the [MIT License](LICENSE),
which permits reuse subject to its copyright and license notice requirements.
The external dataset, pretrained model weights, runtime, and dependencies retain
their own terms; the MIT license does not relicense them. See
[CREDITS.md](CREDITS.md). Educational and research use describes the project's
purpose and does not add a restriction to the MIT license.

## Acknowledgements

- Dataset: [rajsahu2004/road-segmentation-data](https://www.kaggle.com/datasets/rajsahu2004/road-segmentation-data) (Kaggle)  
- Segmentation models: [NVIDIA SegFormer](https://huggingface.co/nvidia/segformer-b5-finetuned-ade-640-640), [Meta Mask2Former](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic) via HuggingFace Transformers  
- Runtime: [GNU Octave](https://octave.org/)

