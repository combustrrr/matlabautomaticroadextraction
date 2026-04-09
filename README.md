# MATLAB Automatic Road Edge Detection

A complete pipeline for automatic road edge detection from aerial/satellite imagery using **dual-method intelligent segmentation**.

## Overview

This project implements a four-stage processing pipeline with **three segmentation methods**:
1. **Classical V2** - Multi-feature analysis (HSV color + texture + intensity)
2. **HuggingFace API** - Deep learning (SegFormer, free tier, ~30k calls/month)
3. **Dual Mode** (default) - Runs BOTH, compares accuracy, selects best result

**Pipeline stages:**
1. **Preprocessing** - Grayscale conversion, histogram equalization, Gaussian smoothing
2. **Segmentation** - Binary road-area mask (selectable method, see below)
3. **Edge Detection** - 1-pixel-wide boundaries via Canny + skeletonization
4. **Evaluation** - Precision, Recall, F1-Score, IoU, and Boundary-F1 metrics

## Dataset

This project uses the **Road Segmentation Data** from Kaggle:
- **Source**: [rajsahu2004/road-segmentation-data](https://www.kaggle.com/datasets/rajsahu2004/road-segmentation-data)
- **Current setup**: 10 satellite images with ground truth masks from the training set
- **Dataset location**: `dataset/images/` and `dataset/gt/`

### Using Your Own Dataset

To use your own dataset:
1. Place RGB images in `dataset/images/`
2. Place corresponding ground truth masks in `dataset/gt/` (same filenames)
3. Ground truth should be binary images (0 = non-road, 255 or 1 = road)
4. Run the main script

## Requirements

### Option 1: MATLAB (R2024b or later)
- Image Processing Toolbox
- Computer Vision Toolbox (optional)

### Option 2: GNU Octave (8.x) - **Currently Configured**
Free, open-source alternative to MATLAB.

**Installed packages:**
- `octave-image` - Image processing functions
- `octave-statistics` - Statistical functions

**Installation (Ubuntu/Debian):**
```bash
sudo apt-get install -y octave octave-image octave-statistics
```

## Running the Pipeline

### With Octave (Current Setup)
```bash
octave --no-gui road_edge_detection.m
```

### With MATLAB
```bash
matlab -batch road_edge_detection
```

## Output

Results are saved to the `output/` directory:
- **Edge overlays**: `<image_name>_overlay.png` - Detected edges overlaid on original images
- **Precision-Recall curve**: `precision_recall_curve.png` - PR curve for the last processed image
- **Metric heatmap**: `metric_heatmap.png` - Per-pixel classification visualization (TP/FP/FN/TN)

## Performance Metrics

### Before (Original Otsu Method):
- Mean F1-Score: 0.32
- Mean Precision: 0.22 (78% false detections!)
- False markings: ~40% of image

### After (Improved V2 - Multi-Feature Segmentation):
| Metric   | Mean  | Median | Best Images |
|----------|-------|--------|-------------|
| Precision| 0.60  | 0.65   | 0.79        |
| Recall   | 0.35  | 0.34   | 0.56        |
| F1-Score | 0.43  | 0.42   | 0.62        |
| IoU      | 0.29  | 0.27   | 0.45        |

**Improvements:**
- ✅ **False markings reduced by 62%** (40% → 15%)
- ✅ **Precision tripled** (0.22 → 0.60)
- ✅ **3 images near/within target range** (F1 0.55-0.62)

**Note**: The classical pipeline now provides good precision (60% of detections correct). For higher accuracy, see `segmentRoadMaskImprovedV2.m` comments for U-Net integration points.

## Configuration

Edit parameters in `road_edge_detection.m`:

```matlab
% Preprocessing
gaussianSigma = 2;

% Segmentation method selection
segParams.method = 'dual';  % 'classical' | 'huggingface' | 'dual'

% HuggingFace API configuration (only used if method='huggingface' or 'dual')
segParams.hfToken = 'hf_your_token_here';  % Get free token at https://huggingface.co/settings/tokens
segParams.hfModelUrl = 'https://api-inference.huggingface.co/models/nvidia/segformer-b5-finetuned-ade-640-640';

% Classical segmentation parameters (used for all methods)
segParams.minArea   = 100;   % min connected-component area
segParams.closeRadius = 0;   % morphological closing radius

% Edge Detection
edgeParams.sigma      = 1.0;
edgeParams.lowThresh  = 0.05;
edgeParams.highThresh = 0.15;

% Evaluation
bfRadius = 3;   % tolerance radius for Boundary-F1
```

### Segmentation Methods

| Method | Description | Pros | Cons |
|--------|-------------|------|------|
| **classical** | Multi-feature V2 (HSV + texture) | Fast, no API needed | Lower accuracy (F1 ~0.43) |
| **huggingface** | SegFormer deep learning | Higher accuracy potential | Needs HF token, API calls |
| **dual** ⭐ | Runs BOTH, picks best | Maximum accuracy, fallback | Slower (2x segmentation) |

**HuggingFace Models Available:**
- `nvidia/segformer-b5-finetuned-ade-640-640` - Fast, includes road class
- `facebook/mask2former-swin-large-ade-semantic` - Higher quality, slower
- `Bingsu/SegFormer-B0-trained-cityscapes` - Cityscapes roads

## Project Structure

```
├── road_edge_detection.m           % Main orchestrator script
├── preprocessImage.m               % Stage 1: Image preprocessing
├── segmentRoadMaskImprovedV2.m     % Stage 2a: Classical segmentation (HSV + texture)
├── segmentRoadMaskHuggingFace.m    % Stage 2b: HuggingFace API segmentation
├── segmentRoadMaskDual.m           % Stage 2c: Dual method (runs both, selects best)
├── detectRoadEdges.m               % Stage 3: Edge detection
├── evaluateMetrics.m               % Stage 4: Performance metrics
├── compareMetrics.m                % Metric comparison utilities
├── dataset/
│   ├── images/                     % Input satellite images (10 files)
│   └── gt/                         % Ground truth masks (10 files)
└── output/
    ├── *_overlay.png               % Edge detection visualizations
    ├── precision_recall_curve.png  % PR curve
    └── metric_heatmap.png          % Per-pixel classification heatmap
```

## License

This project is for educational and research purposes.

## Acknowledgments

- Dataset: [Road Segmentation Data on Kaggle](https://www.kaggle.com/datasets/rajsahu2004/road-segmentation-data)
- Developed with GNU Octave for accessibility
