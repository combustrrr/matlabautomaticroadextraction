# GNU Octave Automatic Road Edge Detection

A clean road-edge detection pipeline for aerial/satellite imagery using:
- **Local Hugging Face models** (no HF API calls)
- **Classical V2 segmentation fallback**
- **GNU Octave runtime**

## Overview

Pipeline stages:
1. Preprocessing (`preprocessImage.m`)
2. Segmentation (`segmentRoadMaskHuggingFace.m` with Classical V2 fallback)
3. Edge detection (`detectRoadEdges.m`)
4. Evaluation (`evaluateMetrics.m`)

## Requirements

### GNU Octave (required)
- GNU Octave 8.x
- `octave-image`
- `octave-statistics`

Install on Ubuntu/Debian:
```bash
sudo apt-get install -y octave octave-image octave-statistics
```

### Python dependencies (for local HF inference)
```bash
pip install transformers torch torchvision Pillow
```

## Run

```bash
octave --no-gui road_edge_detection.m
```

Optional: start persistent local HF server first (faster batch processing):
```bash
./start_hf_server.sh
```

## Configuration

Edit `road_edge_detection.m`:

```matlab
% Local Hugging Face model key
segParams.modelKey = 'segformer-b5-ade';

% Classical cleanup parameters
segParams.minArea = 150;
segParams.closeRadius = 2;
```

Supported local model keys:
- `segformer-b5-ade`
- `mask2former-ade`
- `segformer-b0-cityscapes`

## Behavior

- Primary segmentation path: local HF model via `transformers`.
- If HF path fails, the code automatically falls back to **Classical V2**.
- No Hugging Face API token or API endpoint is used.
- The main script is GNU Octave-only and errors out when run outside Octave.

## Dataset

Expected folders:
- `dataset/images/` (input images)
- `dataset/gt/` (ground truth masks with matching filenames)

If no dataset is found, synthetic demo data is generated automatically.

## Output

Saved to `output/`:
- `*_overlay.png`
- `precision_recall_curve.png`
- `metric_heatmap.png`

