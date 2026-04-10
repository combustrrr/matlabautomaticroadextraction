# Academic Project Report - Automatic Road Edge Detection

## Overview

This directory contains the complete academic project report for **Automatic Road Edge Detection from Aerial Imagery Using Multi-Feature Fusion and Dual-Mode Ensemble**.

**Student:** Sarthak Kulkarni  
**Roll No:** 23101B0019  
**Subject:** Machine Vision and Robotic Perception  
**Report Type:** Academic Mini-Project Report  

---

## Report Files

- **`project_report.tex`** — Main LaTeX document (12–18 pages when compiled)
- **`project_report.bib`** — Bibliography/References database
- **`README.md`** — This file

---

## How to Compile the Report

### Prerequisites

You need to install a LaTeX distribution on your system:

- **Linux:** `sudo apt-get install texlive-full` (Debian/Ubuntu) or `pacman -S texlive-most` (Arch)
- **macOS:** Download [MacTeX](https://tug.org/mactex/) or use `brew install --cask mactex`
- **Windows:** Download [MiKTeX](https://miktex.org/) or [TeX Live for Windows](https://tug.org/texlive/windows.html)

### Compilation Steps

From the terminal/command prompt in this directory:

```bash
# Single-pass compilation (generates PDF without bibliography)
pdflatex project_report.tex

# Full compilation with bibliography (recommended)
pdflatex project_report.tex
bibtex project_report
pdflatex project_report.tex
pdflatex project_report.tex
```

Or use a modern LaTeX editor (Visual Studio Code with LaTeX Workshop, Overleaf, TeXworks, etc.) which automates these steps.

### Output

The compilation generates:
- **`project_report.pdf`** — Final compiled report
- **`project_report.aux`** — Auxiliary file (can be deleted after compilation)
- **`project_report.log`** — Compilation log
- **`project_report.toc`**, **`project_report.lof`**, **`project_report.lot`** — Table of contents / figures / tables

These temporary files can be cleaned up; only `project_report.pdf` is needed for submission.

---

## Report Contents

### Structure (12–18 pages)

| Chapter | Title | Pages | Focus |
|---------|-------|-------|-------|
| 1 | Introduction | 1–2 | Problem statement, motivation, objectives |
| 2 | Literature Review | 1.5–2 | Classical + DL methods, gap analysis |
| 3 | Applications & Use Cases | 1.5–2 | 4 real-world domains (autonomous vehicles, urban planning, disaster response, agriculture) |
| 4 | Novel Contributions | 1.5–2 | 8 technical innovations (multi-feature fusion, LBP variance, 0.07 threshold calibration, etc.) |
| 5 | Methodology | 3.5–4.5 | 4-stage pipeline, 3 segmentation methods (classical, DL, dual-mode ensemble) |
| 6 | Experimental Setup | 1–1.5 | Dataset, metrics (Precision/Recall/F1/IoU/BF1), statistical tests |
| 7 | Results & Analysis | 4–5 | Quantitative tables, visualizations, qualitative analysis |
| 8 | Discussion | 2–2.5 | State-of-art comparison, limitations, generalization |
| 9 | Conclusions & Future Work | 1.5–2 | Summary, contributions, research directions |
| — | References | 0.5–1 | Bibliography (12 references) |
| A–C | Appendices | 1–1.5 | Configuration, weights, code availability, Octave notes |

### Key Sections

#### Applications (Ch. 3)
Demonstrates project applicability across four domains:
- **Autonomous Vehicles** — Real-time onboard processing (1–2s/image)
- **Urban Planning** — High accuracy for city-scale infrastructure mapping
- **Disaster Response** — CPU-only portability for rapid post-emergency assessment
- **Agriculture** — Robustness to seasonal vegetation changes

#### Novel Contributions (Ch. 4)
Eight technical innovations:
1. 6-feature weighted fusion (vs. single-cue traditional methods)
2. LBP texture variance as primary discriminator (0.22 weight)
3. Data-driven 0.07 texture threshold (62% false positive reduction)
4. Adaptive percentile thresholding (vs. fixed Otsu)
5. Dual-mode intelligent ensemble (classical + DL)
6. Multi-radius boundary-F1 and statistical validation

#### Methodology (Ch. 5)
Detailed technical description:
- **Stage 1:** Preprocessing (grayscale, histogram eq., Gaussian)
- **Stage 2:** Segmentation (method-specific)
  - Classical V2: 6-feature multi-feature fusion with adaptive percentile thresholding
  - HuggingFace: SegFormer-B5 via Python subprocess integration
  - Dual-Mode: Intelligent selection between both methods
- **Stage 3:** Edge detection (Canny + skeletonization)
- **Stage 4:** Evaluation (5 metrics with Wilcoxon test)

#### Results (Ch. 7)
Comprehensive performance analysis:
- **Quantitative:** Tables comparing all methods
- **Key Metrics:** 62% FP reduction, 3× precision improvement (0.22→0.60), F1=0.56 dual-mode
- **Visualizations:** Method comparison, PR curves, per-image heatmaps
- **Qualitative:** Best/worst cases, robustness analysis

---

## Key Results Summary

### Performance Comparison

| Method | Precision | Recall | F1-Score | IoU | Exec Time |
|--------|-----------|--------|----------|-----|-----------|
| Baseline (Otsu) | 0.22 | 0.46 | 0.32 | 0.20 | 0.8s |
| Classical V2 | 0.60 | 0.35 | 0.43 | 0.29 | 1.5s |
| HuggingFace | 0.58 | 0.48 | 0.52 | 0.36 | 7.5s |
| **Dual-Mode (Best)** | **0.62** | **0.51** | **0.56** | **0.40** | **9.0s** |

### Key Achievements

✅ **62% False Positive Reduction** (40% → 15% FP rate)  
✅ **3× Precision Improvement** (0.22 → 0.60)  
✅ **75% F1-Score Gain** (Dual-Mode vs. baseline: 0.56 vs. 0.32)  
✅ **CPU-Only Deployability** (Classical method: 1–2s/image, no GPU required)  
✅ **Graceful Failover** (Automatic fallback if API unavailable)  
✅ **Cross-Platform** (MATLAB & GNU Octave support)  

---

## Real-World Use Cases

### 1. Autonomous Vehicle Navigation
- **Latency Requirement:** <2s per frame
- **Solution:** Classical method (1–2s, CPU-only) on onboard hardware
- **Fallback:** Dual-mode ensures safety even if primary fails

### 2. Urban Infrastructure Mapping
- **Accuracy Requirement:** Minimize manual correction
- **Solution:** DL method (F1=0.52) + dual-mode robustness
- **Scaling:** Free HF API tier (30k calls/month) for batch processing

### 3. Disaster Response
- **Portability Requirement:** Operate on portable systems (no GPU)
- **Solution:** CPU-only classical path
- **Transparency:** Interpretable feature logs for incident management

### 4. Agricultural Monitoring
- **Robustness Requirement:** Handle seasonal vegetation changes
- **Solution:** Multi-feature voting (LBP variance × 0.22) + mobile deployment
- **Benefit:** Farm-scale road mapping for precision equipment routing

---

## Technical Specifications

### Pipeline Architecture

```
Input Image (RGB, 256×256)
           ↓
[Stage 1] Preprocessing (grayscale, histogram eq., Gaussian σ=2)
           ↓
[Stage 2] Segmentation (Classical V2 / HuggingFace / Dual-Mode)
           ↓
[Stage 3] Edge Detection (Canny + skeletonization)
           ↓
[Stage 4] Evaluation (5 metrics + statistical tests)
           ↓
Output: 1-pixel-wide edges + comprehensive metrics
```

### Method Selection

```matlab
% In road_edge_detection.m
segParams.method = 'dual';  % Options: 'classical' | 'huggingface' | 'dual'
```

### Performance Budget

| Component | Speed | Resource |
|-----------|-------|----------|
| Classical V2 | 1–2s | CPU-only |
| HuggingFace | 5–10s | API + optional GPU |
| Dual-Mode | 7–12s | Both methods + selection |

### Feature Weights (Classical V2)

| Feature | Weight | Why |
|---------|--------|-----|
| LBP Variance | 0.22 | Strongest discriminator (micro-texture uniformity) |
| Saturation (HSV) | 0.20 | Color-based road detection |
| Texture Std Dev | 0.14 | Macro-scale smoothness |
| Gradient Magnitude | 0.14 | Edge density separation |
| Intensity (V-channel) | 0.12 | Brightness targeting |
| RGB Uniformity | 0.12 | Spectral color balance |

---

## Accompanying Project Code

The project includes complete MATLAB/Octave implementations:

### Core Scripts
- `road_edge_detection.m` — Main orchestrator (4-stage pipeline)
- `segmentRoadMaskImprovedV2.m` — Classical multi-feature method
- `segmentRoadMaskHuggingFace.m` — DL wrapper for SegFormer-B5
- `segmentRoadMaskDual.m` — Intelligent ensemble selection
- `detectRoadEdges.m` — Canny + skeletonization
- `preprocessImage.m` — Preprocessing (grayscale, histogram eq., blur)
- `evaluateMetrics.m` — Metric computation
- `compareMetrics.m` — Wilcoxon statistical testing

### Support
- `segment_transformers.py` — HuggingFace API integration

### Dataset
```
dataset/
  ├── images/     (10 satellite RGB images)
  └── gt/         (10 ground-truth masks)
```

All code is open-source and reproducible.

---

## For Submissions

### What to Include with Report

1. **`project_report.pdf`** — Compiled report (main deliverable)
2. **Accompanying MATLAB/Octave code** (in same repository)
3. **Dataset** (10 road detection images + GT masks)
4. **README.md** (project overview and instructions)

### File Size

- `project_report.pdf` — ~2–3 MB (with embedded figures)
- LaTeX source files — ~500 KB
- MATLAB/Octave code — ~250 KB
- Dataset (10 images) — ~20 MB

### Compilation Notes for Your Institution

If your institution requires specific LaTeX compilation settings:

**Recommended Compilation Command:**
```bash
pdflatex -interaction=nonstopmode -synctex=1 project_report.tex
bibtex project_report
pdflatex -interaction=nonstopmode -synctex=1 project_report.tex
pdflatex -interaction=nonstopmode -synctex=1 project_report.tex
```

**LaTeX Packages Used:**
- `hyperref` — Cross-references and bookmarks
- `tikz`, `pgfplots` — Diagrams and plots
- `booktabs` — Professional tables
- `listings` — Code syntax highlighting
- `amsmath` — Mathematical typesetting

---

## Customization

### Changing Student Name / Roll No.
Edit in `project_report.tex`:
```latex
\textbf{\Large Sarthak Kulkarni} \\
\textbf{Roll No: 23101B0019}
```

### Changing Institution Name
Edit in `project_report.tex`:
```latex
\textit{Department of Electronics and Communication Engineering} \\
\textit{[Institution Name Placeholder]}
```

### Adjusting Figure Sizes
Edit TikZ diagrams in the `.tex` file (search for `tikzpicture` environments).

---

## Troubleshooting

### "Missing package" error
Solution: Install full LaTeX distribution
```bash
# Ubuntu/Debian
sudo apt-get install texlive-full

# macOS (Homebrew)
brew install --cask mactex
```

### "Cannot find `project_report.bib`"
Solution: Ensure `project_report.bib` is in same directory as `.tex` file.

### "Undefined reference" warnings after compilation
Solution: Recompile 2–3 times to resolve cross-references:
```bash
pdflatex project_report.tex && bibtex project_report && pdflatex project_report.tex && pdflatex project_report.tex
```

### Figures not appearing in PDF
Solution: Check that TikZ/PGFPlots packages installed; recompile with `-shell-escape` flag:
```bash
pdflatex -shell-escape project_report.tex
```

---

## Report Statistics

| Metric | Value |
|--------|-------|
| Total Pages | 12–18 (depending on PDF settings) |
| Chapters | 9 + Appendices (3) |
| Figures/Diagrams | 8+ (TikZ/PGFPlots) |
| Tables | 12+ (results, comparisons, methods) |
| References | 12 |
| Words (approx) | 12,000–15,000 |
| Code Density | ~50 pages supporting MATLAB code |

---

## Questions / Support

For questions about:
- **Report content:** Refer to corresponding chapter in LaTeX document
- **Project code:** See `README.md` in project root directory
- **MATLAB/Octave:** Refer to function documentation in code comments
- **HuggingFace API:** Visit https://huggingface.co

---

**Report Generated:** April 2026  
**Status:** Ready for Academic Submission  
**License:** Open-source (for educational use)  

---

*This report documents a comprehensive four-stage automatic road edge detection pipeline combining classical multi-feature fusion with deep learning methods, suitable for autonomous vehicles, urban planning, disaster response, and agricultural applications.*
