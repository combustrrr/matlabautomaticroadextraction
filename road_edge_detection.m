% road_edge_detection.m
%
% Main orchestrator script for the MATLAB Automatic Road Edge Detection
% pipeline.
%
% PURPOSE
% -------
% This script loads a dataset of aerial / satellite images together with
% their ground-truth road-edge labels, runs the full four-stage processing
% pipeline on every image, aggregates performance metrics, and produces
% visualisation outputs (edge overlays, Precision-Recall curves, and an
% optional per-pixel metric heatmap).
%
% PIPELINE STAGES
% ---------------
%   1. preprocessImage    – grayscale conversion, histogram equalization, Gaussian smoothing
%   2. segmentRoadMask    – binary road-area mask via adaptive thresholding
%   3. detectRoadEdges    – 1-pixel-wide boundaries via Canny + skeletonise
%   4. evaluateMetrics    – precision, recall, F1, IoU, Boundary-F1
%
% DATASET LAYOUT EXPECTED
% -----------------------
%   <datasetDir>/images/   – raw RGB images   (e.g. aerial1.png, …)
%   <datasetDir>/gt/       – ground-truth masks with the *same* filenames
%
% If the dataset directory does not exist the script creates a small
% synthetic demo dataset so that the code can be exercised without external
% data.
%
% OUTPUTS
% -------
%   • Per-image edge-overlay figures saved to <outputDir>
%   • Precision-Recall curve figure
%   • Optional metric-heatmap figure
%   • Console summary (mean / median / std of all metrics)
%
% =========================================================================

clc; clear; close all;

% =========================================================================
% SECTION 1 – CONFIGURATION  (edit these values to change behaviour)
% =========================================================================

% --- Dataset paths -------------------------------------------------------
datasetDir = fullfile(pwd, 'dataset');   % root folder of the dataset
imageDir   = fullfile(datasetDir, 'images');
gtDir      = fullfile(datasetDir, 'gt');
outputDir  = fullfile(pwd, 'output');    % where results are written

% --- Preprocessing parameters --------------------------------------------
gaussianSigma = 2;     % sigma for Gaussian smoothing in preprocessImage

% --- Segmentation parameters ---------------------------------------------
segParams.thresholdMethod = 'otsu';  % 'otsu' | 'adaptive'
segParams.minArea         = 50;      % min connected-component area (px) to keep
segParams.closeRadius     = 0;       % disk radius for optional closing (0 = disabled)

% --- Edge-detection parameters -------------------------------------------
edgeParams.sigma      = 1.0;
edgeParams.lowThresh  = 0.05;
edgeParams.highThresh = 0.15;

% --- Evaluation parameters -----------------------------------------------
bfRadius = 3;   % tolerance radius (px) for Boundary-F1

% --- Precision-Recall curve thresholds -----------------------------------
prThresholds = linspace(0, 1, 20);   % binarisation thresholds to sweep

% --- Display options -----------------------------------------------------
showHeatmap = true;    % set false to skip per-pixel heatmap generation

% --- Acceptance criteria -------------------------------------------------
% Method type controls which benchmark thresholds are applied.
%   'classical'     Otsu / Canny pipeline  (F1: 0.60–0.75, IoU > 0.70)
%   'deep learning' U-Net / CNN pipeline   (F1 > 0.80,     IoU: 0.75–0.90)
acceptanceMethod   = 'classical';
if strcmpi(acceptanceMethod, 'deep learning')
    acceptance.f1Min   = 0.80;
    acceptance.f1Max   = 1.00;
    acceptance.iouMin  = 0.75;
else                           % classical
    acceptance.f1Min   = 0.60;
    acceptance.f1Max   = 0.75;
    acceptance.iouMin  = 0.70;
end
acceptance.bf1Gap  = 0.20;   % BF1 may be this much lower than IoU (normal)

% =========================================================================
% SECTION 2 – BOOTSTRAP: create a synthetic demo dataset if none exists
% =========================================================================

if ~isfolder(imageDir) || numel(dir(fullfile(imageDir, '*.png'))) == 0
    fprintf('[INFO] No dataset found – generating synthetic demo images …\n');
    createSyntheticDataset(imageDir, gtDir, 3);
end

% =========================================================================
% SECTION 3 – DISCOVER IMAGES
% =========================================================================

if ~isfolder(outputDir)
    mkdir(outputDir);
end

imageFiles = [dir(fullfile(imageDir, '*.png')); ...
              dir(fullfile(imageDir, '*.jpg')); ...
              dir(fullfile(imageDir, '*.tif'))];

if isempty(imageFiles)
    error('road_edge_detection:noImages', ...
          'No images found in "%s".', imageDir);
end

nImages = numel(imageFiles);
fprintf('[INFO] Found %d image(s) to process.\n\n', nImages);

% =========================================================================
% SECTION 4 – METRIC STORAGE
% =========================================================================

precisions  = zeros(nImages, 1);
recalls     = zeros(nImages, 1);
f1Scores    = zeros(nImages, 1);
ious        = zeros(nImages, 1);
bf1Scores   = zeros(nImages, 1);
execTimes   = zeros(nImages, 1);

% =========================================================================
% SECTION 5 – MAIN PROCESSING LOOP
% =========================================================================

for i = 1 : nImages

    imgFile  = imageFiles(i).name;
    imgPath  = fullfile(imageDir, imgFile);
    gtPath   = fullfile(gtDir,    imgFile);   % ground-truth has same name

    fprintf('[%d/%d] Processing: %s\n', i, nImages, imgFile);
    tStart = tic;

    % -----------------------------------------------------------------
    % 5a. Load image
    % -----------------------------------------------------------------
    img = imread(imgPath);

    % -----------------------------------------------------------------
    % 5b. Load ground-truth mask (if available, else use zeros)
    % -----------------------------------------------------------------
    if isfile(gtPath)
        gtRaw  = imread(gtPath);
        if size(gtRaw, 3) == 3
            gtMask = logical(rgb2gray(gtRaw) > 127);
        else
            gtMask = logical(gtRaw > 127);
        end
    else
        warning('road_edge_detection:noGT', ...
                'Ground-truth not found for "%s"; metrics will be zero.', imgFile);
        gtMask = false(size(img, 1), size(img, 2));
    end

    % -----------------------------------------------------------------
    % 5c. Stage 1 – Preprocess
    % -----------------------------------------------------------------
    pre = preprocessImage(img, gaussianSigma);

    % -----------------------------------------------------------------
    % 5d. Stage 2 – Segment road mask
    % -----------------------------------------------------------------
    roadMask = segmentRoadMask(pre, segParams);

    % -----------------------------------------------------------------
    % 5e. Stage 3 – Detect road edges
    % -----------------------------------------------------------------
    edges = detectRoadEdges(roadMask, edgeParams);

    % -----------------------------------------------------------------
    % 5f. Stage 4 – Evaluate metrics
    % -----------------------------------------------------------------
    [p, r, f, iouVal, bf1] = evaluateMetrics(roadMask, gtMask, bfRadius);

    execTimes(i)  = toc(tStart);
    precisions(i) = p;
    recalls(i)    = r;
    f1Scores(i)   = f;
    ious(i)       = iouVal;
    bf1Scores(i)  = bf1;

    fprintf('   Precision=%.4f  Recall=%.4f  F1=%.4f  IoU=%.4f  BF1=%.4f  (%.2fs)\n', ...
            p, r, f, iouVal, bf1, execTimes(i));

    % -----------------------------------------------------------------
    % 5g. Visualisation – overlay edges onto original image
    % -----------------------------------------------------------------
    overlayImg = overlayEdges(img, edges);

    figHandle = figure('Visible', 'off');
    imshowpair(img, overlayImg, 'montage');
    title(sprintf('Road Edge Detection — %s', imgFile), 'Interpreter', 'none');

    [~, baseName] = fileparts(imgFile);
    saveas(figHandle, fullfile(outputDir, [baseName '_overlay.png']));
    close(figHandle);

end

% =========================================================================
% SECTION 6 – AGGREGATE STATISTICS
% =========================================================================

fprintf('\n=== AGGREGATE METRICS (n=%d images) ===\n', nImages);
printStats('Precision',  precisions);
printStats('Recall',     recalls);
printStats('F1-Score',   f1Scores);
printStats('IoU',        ious);
printStats('BF1',        bf1Scores);
printStats('Exec time (s)', execTimes);

% =========================================================================
% SECTION 6.5 – ACCEPTANCE CRITERIA CHECK
% =========================================================================

fprintf('\n=== ACCEPTANCE CRITERIA (%s method) ===\n', acceptanceMethod);
checkAcceptance('F1-Score', mean(f1Scores),  acceptance.f1Min,  acceptance.f1Max);
checkAcceptance('IoU',      mean(ious),       acceptance.iouMin, Inf);
bf1Gap = mean(ious) - mean(bf1Scores);
if bf1Gap <= acceptance.bf1Gap
    fprintf('  BF1 gap (IoU − BF1 = %.4f)        [ PASS ]  within %.0f%% tolerance\n', ...
            bf1Gap, acceptance.bf1Gap * 100);
else
    fprintf('  BF1 gap (IoU − BF1 = %.4f)        [ NOTE ]  exceeds %.0f%% tolerance – boundary alignment may need improvement\n', ...
            bf1Gap, acceptance.bf1Gap * 100);
end

% =========================================================================
% SECTION 7 – PRECISION-RECALL CURVE
% =========================================================================
% Reprocess the LAST image across a range of thresholds to demonstrate
% a PR curve.  In a full study you would average across all images.

fprintf('\n[INFO] Generating Precision-Recall curve for: %s\n', ...
        imageFiles(end).name);

img_pr = imread(fullfile(imageDir, imageFiles(end).name));
pre_pr = preprocessImage(img_pr, gaussianSigma);

% Obtain raw confidence map (distance transform of the smoothed grayscale)
confidenceMap = im2double(pre_pr);

gtPathPR = fullfile(gtDir, imageFiles(end).name);
if isfile(gtPathPR)
    gtRawPR  = imread(gtPathPR);
    if size(gtRawPR, 3) == 3
        gtMaskPR = logical(rgb2gray(gtRawPR) > 127);
    else
        gtMaskPR = logical(gtRawPR > 127);
    end
else
    gtMaskPR = false(size(img_pr, 1), size(img_pr, 2));
end

nThr       = numel(prThresholds);
prCurveP   = zeros(nThr, 1);
prCurveR   = zeros(nThr, 1);

for k = 1 : nThr
    predBin = confidenceMap >= prThresholds(k);
    [pk, rk, ~, ~, ~] = evaluateMetrics(predBin, gtMaskPR, bfRadius);
    prCurveP(k) = pk;
    prCurveR(k) = rk;
end

figPR = figure('Name', 'Precision-Recall Curve', 'Visible', 'off');
plot(prCurveR, prCurveP, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 4);
xlabel('Recall');
ylabel('Precision');
title('Precision-Recall Curve');
xlim([0 1]); ylim([0 1]);
grid on;
saveas(figPR, fullfile(outputDir, 'precision_recall_curve.png'));
close(figPR);
fprintf('[INFO] PR curve saved to output/precision_recall_curve.png\n');

% =========================================================================
% SECTION 8 – OPTIONAL METRIC HEATMAP
% =========================================================================

if showHeatmap
    % Visualise the per-pixel contribution to the F1 score as a heatmap.
    % True-positives (green), false-positives (red), false-negatives (blue).

    img_hm   = imread(fullfile(imageDir, imageFiles(end).name));
    pre_hm   = preprocessImage(img_hm, gaussianSigma);
    roadMask_hm = segmentRoadMask(pre_hm, segParams);

    gtPathHM = fullfile(gtDir, imageFiles(end).name);
    if isfile(gtPathHM)
        gtRawHM  = imread(gtPathHM);
        if size(gtRawHM, 3) == 3
            gtMaskHM = logical(rgb2gray(gtRawHM) > 127);
        else
            gtMaskHM = logical(gtRawHM > 127);
        end
    else
        gtMaskHM = false(size(img_hm, 1), size(img_hm, 2));
    end

    % Build a label map: 0=TN, 1=TP, 2=FP, 3=FN
    labelMap = zeros(size(roadMask_hm), 'uint8');
    labelMap( roadMask_hm &  gtMaskHM) = 1;   % TP – will show as green
    labelMap( roadMask_hm & ~gtMaskHM) = 2;   % FP – will show as red
    labelMap(~roadMask_hm &  gtMaskHM) = 3;   % FN – will show as blue

    figHM = figure('Name', 'Metric Heatmap', 'Visible', 'off');
    imagesc(labelMap);
    colormap([0.15 0.15 0.15;   % 0 – TN  (dark grey)
              0.20 0.80 0.20;   % 1 – TP  (green)
              0.90 0.20 0.20;   % 2 – FP  (red)
              0.20 0.40 0.90]); % 3 – FN  (blue)
    colorbar('Ticks', [0 1 2 3], ...
             'TickLabels', {'TN', 'TP', 'FP', 'FN'});
    title('Per-Pixel Classification Heatmap');
    axis image off;
    saveas(figHM, fullfile(outputDir, 'metric_heatmap.png'));
    close(figHM);
    fprintf('[INFO] Heatmap saved to output/metric_heatmap.png\n');
end

fprintf('\n[INFO] All outputs saved to: %s\n', outputDir);

% =========================================================================
% LOCAL HELPER FUNCTIONS
% =========================================================================

function rgb = overlayEdges(img, edges)
% overlayEdges  Return a copy of img with detected edge pixels set to white.
    rgb = img;
    if size(rgb, 3) == 1
        rgb = repmat(rgb, [1 1 3]);
    end
    edgeMask = repmat(edges, [1 1 3]);
    rgb(edgeMask) = 255;
end

% -------------------------------------------------------------------------

function printStats(name, values)
% printStats  Print mean, median, and standard deviation for a metric array.
    fprintf('  %-16s  mean=%.4f  median=%.4f  std=%.4f\n', ...
            name, mean(values), median(values), std(values));
end

% -------------------------------------------------------------------------

function checkAcceptance(name, value, minVal, maxVal)
% checkAcceptance  Print a PASS / FAIL line for a single metric threshold.
    if value >= minVal
        status = 'PASS';
    else
        status = 'FAIL';
    end
    if isinf(maxVal)
        fprintf('  %-16s = %.4f  (min %.2f)           [ %s ]\n', ...
                name, value, minVal, status);
    else
        fprintf('  %-16s = %.4f  (expected %.2f–%.2f)  [ %s ]\n', ...
                name, value, minVal, maxVal, status);
    end
end

% -------------------------------------------------------------------------

function createSyntheticDataset(imageDir, gtDir, n)
% createSyntheticDataset  Generate n simple synthetic aerial-like images and
%                          corresponding binary road masks for testing.
    if ~isfolder(imageDir), mkdir(imageDir); end
    if ~isfolder(gtDir),    mkdir(gtDir);    end

    rng(42);   % reproducible
    H = 256; W = 256;

    % Synthetic-image constants
    terrainMean   = 100;  % mean pixel intensity (0-255) for background terrain
    terrainStd    = 30;   % std-dev of terrain intensity variation
    roadWidthPx   = 12;   % half-width in pixels of each synthetic road strip
    roadBright    = 200;  % base brightness of road surface (0-255)
    roadBrightVar = 20;   % random brightness variation across road pixels

    for k = 1 : n
        % Background: random green-ish terrain
        % terrainMean ± terrainStd simulates mixed vegetation / soil colours
        base       = uint8(terrainMean + terrainStd * randn(H, W, 3));
        base(:,:,1)= uint8(max(0, min(255, double(base(:,:,1)) - 20)));  % reduce red
        base(:,:,2)= uint8(max(0, min(255, double(base(:,:,2)) + 20)));  % boost green

        % Synthetic road: a bright horizontal + vertical strip
        % roadWidthPx is the half-width so the full strip is 2*roadWidthPx+1 px
        road = false(H, W);
        rowC = round(H/2) + round(20*(rand-0.5));
        colC = round(W/2) + round(20*(rand-0.5));
        road(max(1,rowC-roadWidthPx):min(H,rowC+roadWidthPx), :) = true;
        road(:, max(1,colC-roadWidthPx):min(W,colC+roadWidthPx)) = true;

        % Make road pixels bright grey
        % roadBright ± roadBrightVar simulates slight surface-texture variation
        roadRGB      = base;
        roadRGB(repmat(road,[1 1 3])) = uint8(roadBright + roadBrightVar*rand);

        % Add noise
        noise       = uint8(10 * randn(H, W, 3));
        finalImg    = uint8(max(0, min(255, double(roadRGB) + double(noise))));

        fname = sprintf('aerial%d.png', k);
        imwrite(finalImg,      fullfile(imageDir, fname));
        imwrite(uint8(road)*255, fullfile(gtDir,    fname));
    end

    fprintf('[INFO] Synthetic dataset written (%d images).\n', n);
end
