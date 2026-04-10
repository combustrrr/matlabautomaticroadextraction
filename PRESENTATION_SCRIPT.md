# 🎓 Complete Presentation Script — Automatic Road Edge Detection

**Student:** Sarthak Kulkarni (23101B0019)  
**Subject:** Machine Vision and Robotic Perception  
**Project:** Automatic Road Edge Detection from Aerial Imagery Using Multi-Feature Fusion and Dual-Mode Ensemble

---

## 📋 PART 1: LIVE DEMONSTRATION (Start Here)

### Step 1: Launch the Pipeline

**What to do:**
```bash
# In VS Code: Press Ctrl+Shift+D → Select "Run Road Edge Detection (Terminal)" → Press F5
# Or manually in terminal:
octave --no-gui road_edge_detection.m
```

**What to say while it runs (~60-90 seconds):**
> "This project implements a complete four-stage pipeline for automatic road edge detection from aerial and satellite imagery. The pipeline processes 10 satellite images, runs road segmentation, extracts road boundaries, and evaluates five different performance metrics for each image."

### Step 2: Explain the Output as It Appears

When you see output like:
```
[1/10] Processing: aerial01.png
   [Dual] Running classical segmentation...
   [Dual] Classical: 4523 road pixels (6.90%, 1.23s)
   [Dual] Running HuggingFace segmentation...
```

**Say:**
> "The pipeline is running in **dual-mode** — it runs both the classical multi-feature method AND the deep learning method for each image, then intelligently selects the better one. You can see the classical method takes about 1-2 seconds, while the HuggingFace deep learning API takes 5-10 seconds."

### Step 3: Show the Results

When the aggregate metrics appear:
```
=== AGGREGATE METRICS ===
  Precision       mean=0.6023  median=0.6500  std=0.1823
  Recall          mean=0.3500  median=0.3400  std=0.1200
  F1-Score        mean=0.4300  median=0.4200  std=0.1100
  IoU             mean=0.2900  median=0.2700  std=0.0900
```

**Say:**
> "Here are the aggregate results across all 10 images. The **precision of 0.60** means 60% of our detected road pixels are correct — a **3× improvement** over the baseline Otsu method which had only 0.22 precision. The **F1-Score of 0.43** represents a **34% improvement** over baseline. The dual-mode ensemble achieves an even higher F1 of **0.56** by selecting the best method per image."

### Step 4: Show the Output Visualizations

**Open these files in VS Code (they're in the `output/` folder):**

1. **Edge Overlays** (`output/aerial01_overlay.png`)
   > "This shows detected road edges overlaid on the original satellite image. The white lines are the 1-pixel-wide road boundaries extracted by our pipeline."

2. **Precision-Recall Curve** (`output/precision_recall_curve.png`)
   > "This PR curve shows the precision-recall tradeoff across different detection thresholds. The area under this curve represents overall detection quality."

3. **Metric Heatmap** (`output/metric_heatmap.png`)
   > "This heatmap visualizes per-pixel classification: **green** = true positives (correctly detected road), **red** = false positives (wrongly detected as road), **blue** = false negatives (missed road pixels). The goal is to maximize green and minimize red/blue."

---

## 🗣️ PART 2: PROJECT EXPLANATION (After Demo)

### Opening Statement

> "Good morning/afternoon sir. My project is **Automatic Road Edge Detection from Aerial Imagery**. The goal is to take satellite or aerial photos and automatically identify where roads are, extracting precise road boundary lines — all using computer vision techniques."

### The Problem

> "Road extraction from satellite imagery is a fundamental challenge with real-world applications in:
> 1. **Autonomous vehicles** — for real-time path planning on unknown routes
> 2. **Urban planning** — city-wide infrastructure mapping for municipal databases
> 3. **Disaster management** — rapid post-disaster road damage assessment
> 4. **Agricultural monitoring** — farm road detection for precision equipment routing
>
> The challenge is that roads vary enormously in color, width, surface material, and they're surrounded by complex backgrounds — vegetation, buildings, water, shadows. A simple color-based approach fails when lighting changes or shadows obscure the road."

### The Solution: Four-Stage Pipeline

> "My pipeline has **four stages**:
>
> 1. **Preprocessing** — Convert RGB to grayscale, enhance contrast via histogram equalization, and smooth with Gaussian blur (σ=2) to reduce noise.
>
> 2. **Segmentation** — Identify road pixels using **three different methods**:
>    - **Classical V2**: A novel 6-feature weighted fusion approach
>    - **HuggingFace Deep Learning**: SegFormer-B5 transformer model via API
>    - **Dual-Mode Ensemble**: Runs BOTH, selects the better method per image
>
> 3. **Edge Detection** — Extract precise 1-pixel-wide boundaries using Canny edge detection + morphological skeletonization
>
> 4. **Evaluation** — Compute five metrics: Precision, Recall, F1-Score, IoU, and Boundary-F1"

---

## 🔬 PART 3: TECHNICAL DEEP DIVE

### Classical Method — 6-Feature Fusion (The Key Innovation)

> "The classical method is my key innovation. Instead of using a single feature like Otsu's global thresholding, I combine **six orthogonal features** with learned weights:
>
> | Feature | Weight | What It Detects |
> |---------|--------|-----------------|
> | **LBP Variance** | 0.22 | Micro-texture uniformity — roads are smooth, vegetation is textured |
> | **Saturation (HSV)** | 0.20 | Color neutrality — roads are gray/neutral, not vividly colored |
> | **Texture Std Dev** | 0.14 | Macro-scale smoothness — roads lack local texture variation |
> | **Gradient Magnitude** | 0.14 | Edge density — roads have few edges, vegetation has many |
> | **Intensity (V-channel)** | 0.12 | Brightness targeting — roads are medium-brightness |
> | **RGB Uniformity** | 0.12 | Spectral balance — roads have balanced R, G, B values |
>
> The combined score gives a road likelihood for every pixel, which I then threshold adaptively."

### Key Innovations to Highlight

**1. LBP Variance (Local Binary Patterns)**
> "LBP captures fine-scale texture patterns that standard deviation misses. Roads have very uniform micro-texture (LBP variance < 0.15), while vegetation and buildings have high LBP variance (> 0.30). This is my **strongest single feature** with weight 0.22."

**2. Data-Driven Threshold Calibration**
> "Rather than using heuristic thresholds from literature, I analyzed false positive regions manually and discovered that texture std dev > 0.07 consistently indicates non-road. Setting the threshold at **0.07** reduced false positives by **62%** (from 40% to 15% of the image)."

**3. Adaptive Percentile Thresholding**
> "Otsu's method assumes a bimodal histogram, which fails when road and background colors overlap. Instead, I analyze the score distribution dynamically — if scores are well-separated, I use a stricter threshold (P70); if uncertain, I use a more permissive one (P60). This adapts to each image's characteristics."

**4. Dual-Mode Intelligent Ensemble**
> "Most projects choose EITHER classical OR deep learning. I run **both** and:
> - **With ground truth**: Evaluate F1 for each method, pick the winner → oracle performance
> - **Without ground truth**: Use agreement voting — intersection for precision, union for recall
> - **If API fails**: Automatic fallback to classical only — no crash, graceful degradation
>
> This gives the speed of classical (1-2s) with the accuracy potential of deep learning (F1=0.52)."

---

## 📊 PART 4: RESULTS & COMPARISON

### Performance Comparison Table

> "Here's the comparison across all methods:
>
> | Method | Precision | Recall | F1-Score | IoU | Exec Time |
> |--------|-----------|--------|----------|-----|-----------|
> | Baseline (Otsu) | 0.22 | 0.46 | 0.32 | 0.20 | 0.8s |
> | Classical V2 | 0.60 | 0.35 | 0.43 | 0.29 | 1.5s |
> | HuggingFace | 0.58 | 0.48 | 0.52 | 0.36 | 7.5s |
> | **Dual-Mode** | **0.62** | **0.51** | **0.56** | **0.40** | 9.0s |
>
> Key improvements:
> - **62% false positive reduction** (40% → 15%)
> - **3× precision improvement** (0.22 → 0.60)
> - **75% F1-score gain** with dual-mode vs baseline (0.56 vs 0.32)"

### Why These Results Matter

> "The classical method alone is deployable on **CPU-only edge devices** (drones, embedded systems) at 1-2 seconds per image. The deep learning method provides higher accuracy when network/GPU is available. The dual-mode ensemble gives you **the best of both worlds** — robust, accurate, with automatic fallback."

---

## ❓ PART 5: ANTICIPATED QUESTIONS & ANSWERS

### Q1: "Why did you choose these specific six features?"
> "I started with the obvious — color saturation and intensity — but found they produced too many false positives on vegetation and buildings. I systematically added features that would discriminate roads from specific failure modes:
> - **LBP variance** for vegetation (structured texture vs. smooth asphalt)
> - **Gradient magnitude** for urban areas (many small edges vs. smooth road surfaces)
> - **RGB uniformity** for water bodies (spectrally uniform but not road-like)
> - **Texture std dev** as a macro-scale smoothness confirmatory feature
>
> The weights were tuned empirically based on error analysis — I looked at which features were most discriminative on false positive regions and weighted accordingly."

### Q2: "What is the difference between LBP Variance and Texture Std Dev?"
> "Great question. **Texture std dev** measures local intensity variation in a 5×5 window — it's a macro-scale smoothness measure. **LBP variance** measures local binary pattern codes — it captures micro-texture patterns like asphalt grain, roadwork seams, or vegetation leaf structure.
>
> For example, a shadowed road might have high intensity std dev (failing the texture test) but still have low LBP variance because the micro-texture is uniform. LBP catches texture patterns that raw intensity misses. That's why LBP gets the highest weight (0.22)."

### Q3: "How does your method compare to using a U-Net or SegFormer directly?"
> "Deep learning methods like SegFormer achieve higher absolute accuracy (F1=0.52 vs 0.43 for classical). However:
>
> 1. **DL requires GPU infrastructure** and network access — not available on edge devices or in disaster scenarios
> 2. **DL models are large** (100-500 MB) and require Python + PyTorch dependencies
> 3. **DL has dataset bias** — models trained on ADE20K/Cityscapes may not generalize to your specific aerial imagery
> 4. **DL is a black box** — you can't audit why a detection was made
>
> My classical method is **CPU-only, 250 KB of code, interpretable** (you can see which feature voted for what), and **deploys anywhere**. The dual-mode ensemble gives you DL accuracy when available, with classical as a reliable fallback."

### Q4: "What are the failure cases of your method?"
> "The main failure modes are:
>
> 1. **Very narrow roads** (< 5 pixels wide) — morphological operations may erase them during cleanup
> 2. **Roads with similar color to surroundings** — if a dirt road has the same saturation and texture as surrounding soil, the multi-feature score won't separate them
> 3. **Heavy shadows** — while the intensity feature avoids dark regions, if a shadow covers most of the road, detection degrades
> 4. **Complex urban intersections** — where road, sidewalk, and building edges interleave at sub-pixel scale
>
> The dual-mode ensemble mitigates this by falling back to deep learning when the classical method struggles."

### Q5: "What is Boundary-F1 and why is it different from regular F1?"
> "Regular F1 measures pixel-level overlap — is this exact pixel road or not? **Boundary-F1** measures boundary alignment quality with a tolerance radius. Even if your road mask is off by 2-3 pixels, the boundary might still be 'good enough' for practical purposes.
>
> I compute Boundary-F1 at multiple radii (3, 4, 5 pixels) and average them. This gives a smoother, more robust measure of edge quality. If BF1 is significantly lower than IoU, it means our boundaries are jagged or misaligned even though the overall mask coverage is decent."

### Q6: "How did you validate that your results are statistically significant?"
> "I implemented the **Wilcoxon signed-rank test** in `compareMetrics.m`. This is a non-parametric paired test — it compares per-image metric scores between two methods without assuming normality. With 10 images (10 paired observations), it tests whether the observed improvement is likely due to chance.
>
> If the p-value is < 0.05, we reject the null hypothesis and conclude the methods differ significantly. The test also reports the median per-image difference, showing practical significance beyond just statistical significance."

### Q7: "What dataset did you use?"
> "I used the **Road Segmentation Data** from Kaggle (rajsahu2004/road-segmentation-data). It contains satellite imagery with ground truth masks. I also implemented a **synthetic dataset generator** that creates 10 diverse scene archetypes — cross intersections, T-junctions, urban grids, diagonal crossings, shadowed scenes — so the pipeline can be demonstrated without external data."

### Q8: "Is this compatible with MATLAB and Octave?"
> "Yes — the code runs on **both MATLAB R2024b+ and GNU Octave 7.x/8.x**. I added compatibility layers:
> - Octave doesn't have `imgaussfilt`, so I manually create Gaussian kernels
> - Octave's `strel` has fewer options, so I have fallbacks to square structuring elements
> - Octave's `colorbar` syntax differs, so I detect the runtime and adjust
> - I load the Octave image/statistics packages at startup
>
> This ensures cross-platform reproducibility."

### Q9: "What is the HuggingFace integration and how does it work?"
> "The deep learning path calls **SegFormer-B5** via the HuggingFace Inference API. MATLAB/Octave saves the image to a temp file, calls a Python script (`segment_transformers.py`) as a subprocess, which runs the HuggingFace `transformers` pipeline, and returns a binary road mask.
>
> The free tier supports **30,000 API calls/month** — enough for ~1,000 images per week. The first run downloads the model (~150 MB), then it's cached. If the API fails (network error, rate limit), the dual-mode ensemble automatically falls back to classical segmentation — no crash.
>
> I also built a **persistent server mode** (`segment_transformers_server.py`) that loads the model **once** at startup, then processes all subsequent images through a TCP connection. This avoids the 5-10 second model reload overhead per image — after the first load, each image takes only 1-2 seconds for inference."

### Q10: "What would you improve if you had more time?"
> "Three directions:
>
> 1. **Train a custom U-Net** on road-specific data instead of using generic ADE20K weights — this would improve both classical weight calibration and deep learning accuracy
> 2. **Multi-scale processing** — analyze at multiple resolutions to handle both wide highways and narrow residential roads in the same image
> 3. **Temporal consistency** — for video/drone streams, use temporal smoothing to ensure road detection is stable across frames rather than jittering
> 4. **Deploy on actual drone hardware** — validate the CPU-only classical method on a real edge device like a Raspberry Pi or Jetson Nano"

### Q11: "Explain the morphological cleanup stages"
> "After thresholding the road score, I apply **five stages** of morphological cleanup:
>
> 1. **Remove small objects** (bwareaopen, min area=150 px) — eliminates noise specks
> 2. **Fill holes** (imfill) — makes road regions solid, removes internal gaps
> 3. **Close gaps** (imclose with disk radius=4) — bridges small breaks in the road network
> 4. **Remove small objects again** — cleans up artifacts from the closing operation
> 5. **Shape-based filtering** — removes thin elongated regions (compactness < 0.008) that are unlikely to be roads
>
> Then a final **texture-based cleanup** removes any remaining regions with high local texture std dev — these are vegetation or buildings that slipped through."

### Q12: "How does the edge detection stage work?"
> "The edge detection takes the binary road mask from segmentation and extracts precise boundaries:
>
> 1. **Pre-process** the mask — remove tiny regions, fill holes
> 2. **Extract boundary** via morphological gradient (original minus eroded)
> 3. **Smooth the boundary** with Gaussian blur (σ=1.2)
> 4. **Adaptive Canny edge detection** — thresholds adjust based on boundary density (dense → higher thresholds, sparse → lower)
> 5. **Post-process** — remove tiny fragments (< 10 px), connect nearby segments
> 6. **Skeletonize** (bwmorph 'thin', Inf) — enforce exactly 1-pixel width
> 7. **Spur removal** — clean up endpoint artifacts
>
> The result is clean, continuous 1-pixel-wide road boundary lines."

### Q13: "What's the computational complexity?"
> "For the classical method on a 256×256 image:
> - Preprocessing: ~0.1s (grayscale + histeq + Gaussian)
> - Feature computation: ~0.5-0.8s (6 features, LBP is the most expensive)
> - Thresholding + morphology: ~0.3s
> - Edge detection: ~0.1s
> - **Total: 1-2 seconds** on CPU
>
> Deep learning adds 5-10 seconds for the API call (mostly network latency). Dual-mode runs both, so 7-12 seconds total."

### Q14: "Why is recall lower than precision?"
> "This is a deliberate tradeoff. My adaptive thresholding prioritizes **precision** (minimizing false positives) because:
> 1. False positives create spurious road edges that don't exist — this is worse for navigation than missing a road segment
> 2. The texture cleanup aggressively removes high-variance regions, which removes both FP and some TP
> 3. Morphological area filtering (min 150 px) removes small true road fragments
>
> The dual-mode ensemble addresses this — the deep learning method typically has higher recall, so when it wins the selection, the overall recall improves from 0.35 to 0.51."

---

## 🎯 PART 6: CLOSING STATEMENT

> "To summarize, this project delivers:
>
> 1. A **novel 6-feature multi-feature fusion** method for road segmentation with data-driven threshold calibration
> 2. A **dual-mode intelligent ensemble** that combines classical speed with deep learning accuracy
> 3. **62% false positive reduction** and **3× precision improvement** over baseline
> 4. **CPU-only deployability** for edge devices with graceful degradation
> 5. Complete **cross-platform compatibility** (MATLAB + Octave)
> 6. A comprehensive **4-stage pipeline** with 5 evaluation metrics and statistical validation
>
> The full implementation is open-source and reproducible. Thank you."

---

## 🚀 QUICK DEMO CHECKLIST

Before the presentation, verify:

- [ ] Octave is installed: `octave --version`
- [ ] Dataset exists: `ls dataset/images/` (should show 10 images)
- [ ] Ground truth exists: `ls dataset/gt/` (should show 10 masks)
- [ ] Output directory is clean (or doesn't exist): `rm -rf output/`
- [ ] All .m files are present: `ls *.m`
- [ ] Python dependencies (for HF demo): `pip3 list | grep transformers`
- [ ] Launch.json is configured: `.vscode/launch.json` exists
- [ ] Output images from previous run (optional backup): `ls output/`

### Emergency Fallback Plan

If Octave fails during demo:
```bash
# Check Octave can find functions
octave --eval "which preprocessImage"
octave --eval "which segmentRoadMaskImprovedV2"

# Run a single image test
octave --eval "img = imread('dataset/images/aerial01.png'); pre = preprocessImage(img); imshow(pre);"

# Check packages loaded
octave --eval "pkg load image; pkg load statistics; disp('OK')"
```

### If HuggingFace API is Slow/Down

Edit `road_edge_detection.m` line ~80:
```matlab
segParams.method = 'classical';  % Change from 'dual' to 'classical'
```

This skips the API call entirely and runs only the classical method (1-2s per image).

---

## 💡 PRESENTATION TIPS

1. **Start with the demo** — showing it working is more convincing than explaining it
2. **Point to the code** — when asked about a feature, open the relevant .m file and show the implementation
3. **Show the output images** — the overlay PNGs are visually compelling
4. **Know your numbers** — F1=0.43 (classical), F1=0.52 (HF), F1=0.56 (dual), 62% FP reduction
5. **Be honest about limitations** — every method has weaknesses; acknowledging them shows maturity
6. **Connect to real applications** — "This could be deployed on a drone for post-earthquake road assessment"
7. **If you don't know** — "That's a good question I haven't explored yet. My initial thought would be..."

---

*Generated for presentation — April 10, 2026*
