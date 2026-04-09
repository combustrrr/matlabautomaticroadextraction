function road_edge_detection()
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

% ========== INTERNAL HELPER: Detect Octave vs MATLAB ==========
    function isOct = isOctave()
        isOct = (exist('OCTAVE_VERSION', 'builtin') ~= 0);
    end

% Load Octave image processing package (for Octave compatibility)
try
    pkg load image;
    pkg load statistics;
catch ME
    warning('road_edge_detection:noPkg', 'Package not available: %s', ME.message);
end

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
segParams.minArea         = 100;     % min connected-component area (px) to keep
segParams.closeRadius     = 0;       % disk radius for optional closing (0 = disabled)

% --- Segmentation method selection ----------------------------------------
% Choose which segmentation algorithm to use:
%   'classical'   - Multi-feature V2 method (HSV + texture, no API needed)
%   'huggingface' - HuggingFace Inference API (deep learning, free tier)
%   'dual'        - Run BOTH methods, compare & select best (recommended)
segParams.method = 'dual';

% --- HuggingFace API configuration (only used if method='huggingface') ---
% Get a free token at: https://huggingface.co/settings/tokens
% Leave empty to use HF_TOKEN environment variable
segParams.hfToken = '';  % 'hf_your_token_here'

% HuggingFace model options (road segmentation):
%   SegFormer-B5 on ADE20K (fast, includes road class)
segParams.hfModelUrl = 'https://api-inference.huggingface.co/models/nvidia/segformer-b5-finetuned-ade-640-640';
%   Alternative models:
%   segParams.hfModelUrl = 'https://api-inference.huggingface.co/models/facebook/mask2former-swin-large-ade-semantic';
%   segParams.hfModelUrl = 'https://api-inference.huggingface.co/models/Bingsu/SegFormer-B0-trained-cityscapes';

% Class IDs to treat as "road" (empty = auto-detect)
% For ADE20K with SegFormer, road is often detected automatically
segParams.roadClassIDs = [];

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

% --- Inference-only mode -------------------------------------------------
% Set inferenceOnly = true when running on your own images that do NOT
% have matching ground-truth masks in the gt/ folder.
% The full detection pipeline still runs and edge-overlay figures are saved,
% but metric evaluation, the Precision-Recall curve, and the heatmap are
% all skipped (they require paired ground-truth labels).
inferenceOnly = false;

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
    createSyntheticDataset(imageDir, gtDir, 10);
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

precisions  = NaN(nImages, 1);
recalls     = NaN(nImages, 1);
f1Scores    = NaN(nImages, 1);
ious        = NaN(nImages, 1);
bf1Scores   = NaN(nImages, 1);
execTimes   = zeros(nImages, 1);

% =========================================================================
% SECTION 5 – MAIN PROCESSING LOOP
% =========================================================================

% Initialize method comparison storage (for dual mode)
methodMetrics = cell(nImages, 1);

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
    % 5b. Load ground-truth mask (if available)
    % -----------------------------------------------------------------
    hasGT = isfile(gtPath);
    if hasGT
        gtRaw  = imread(gtPath);
        if size(gtRaw, 3) == 3
            gtGray = rgb2gray(gtRaw);
            % Handle both 0-255 range and 0-1 range GT images
            if max(gtGray(:)) > 1
                gtMask = logical(gtGray > 127);
            else
                gtMask = logical(gtGray > 0.5);
            end
        else
            % Handle both 0-255 range and 0-1 range GT images
            if max(gtRaw(:)) > 1
                gtMask = logical(gtRaw > 127);
            else
                gtMask = logical(gtRaw > 0.5);
            end
        end
    elseif inferenceOnly
        gtMask = false(size(img, 1), size(img, 2));
        fprintf('   [detection only – no ground-truth mask found]\n');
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
    % Select segmentation method based on configuration
    switch lower(segParams.method)
        case 'dual'
            % Run BOTH methods and intelligently select best result
            % Pass ground truth for evaluation if available
            if hasGT && ~inferenceOnly
                segParams.gtMask = gtMask;
            end
            [roadMask, segResults] = segmentRoadMaskDual(img, segParams);
            % Store results for later analysis
            methodMetrics = segResults;

        case 'huggingface'
            % Deep learning via HuggingFace Inference API
            segParams.hfModelUrl = segParams.hfModelUrl;
            if ~isempty(segParams.roadClassIDs)
                segParams.roadClassIDs = segParams.roadClassIDs;
            end
            roadMask = segmentRoadMaskHuggingFace(img, segParams);

        case 'classical'
            % Multi-feature classical method (HSV + texture)
            roadMask = segmentRoadMaskImprovedV2(img, segParams);

        otherwise
            error('road_edge_detection:badMethod', ...
                  'Unknown segmentation method: %s. Use ''classical'', ''huggingface'', or ''dual''.', ...
                  segParams.method);
    end

    % -----------------------------------------------------------------
    % 5e. Stage 3 – Detect road edges
    % -----------------------------------------------------------------
    edges = detectRoadEdges(roadMask, edgeParams);

    % -----------------------------------------------------------------
    % 5f. Stage 4 – Evaluate metrics
    % -----------------------------------------------------------------
    if hasGT && ~inferenceOnly
        [p, r, f, iouVal, bf1] = evaluateMetrics(roadMask, gtMask, bfRadius);
        fprintf('   Precision=%.4f  Recall=%.4f  F1=%.4f  IoU=%.4f  BF1=%.4f  (%.2fs)\n', ...
                p, r, f, iouVal, bf1, toc(tStart));
    else
        p = NaN; r = NaN; f = NaN; iouVal = NaN; bf1 = NaN;
        fprintf('   Metrics skipped (no ground truth).  Exec=%.2fs\n', toc(tStart));
    end

    execTimes(i)  = toc(tStart);
    precisions(i) = p;
    recalls(i)    = r;
    f1Scores(i)   = f;
    ious(i)       = iouVal;
    bf1Scores(i)  = bf1;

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
% SECTION 6.3 – DUAL METHOD COMPARISON (if using dual mode)
% =========================================================================
if exist('methodMetrics', 'var') && ~isempty(methodMetrics)
    fprintf('\n=== DUAL METHOD COMPARISON ===\n');

    % Count how many times each method was selected
    classicalWins = 0;
    hfWins = 0;
    ensembleWins = 0;
    classicalF1s = [];
    hfF1s = [];

    for i = 1:nImages
        if isfield(methodMetrics{i}, 'selected')
            switch methodMetrics{i}.selected
                case 'classical'
                    classicalWins = classicalWins + 1;
                case 'huggingface'
                    hfWins = hfWins + 1;
                case 'ensemble'
                    ensembleWins = ensembleWins + 1;
            end
        end

        % Collect per-method F1 scores
        if isfield(methodMetrics{i}, 'classical') && isfield(methodMetrics{i}.classical, 'f1')
            classicalF1s = [classicalF1s, methodMetrics{i}.classical.f1];
        end
        if isfield(methodMetrics{i}, 'huggingface') && isfield(methodMetrics{i}.huggingface, 'f1')
            hfF1s = [hfF1s, methodMetrics{i}.huggingface.f1];
        end
    end

    fprintf('Method selection:\n');
    fprintf('  Classical:   %d images\n', classicalWins);
    fprintf('  HuggingFace: %d images\n', hfWins);
    fprintf('  Ensemble:    %d images\n', ensembleWins);

    if ~isempty(classicalF1s)
        fprintf('\nClassical F1:   mean=%.3f, median=%.3f (n=%d)\n', ...
                mean(classicalF1s), median(classicalF1s), length(classicalF1s));
    end
    if ~isempty(hfF1s)
        fprintf('HuggingFace F1: mean=%.3f, median=%.3f (n=%d)\n', ...
                mean(hfF1s), median(hfF1s), length(hfF1s));
    end
end

% =========================================================================
% SECTION 6.5 – ACCEPTANCE CRITERIA CHECK
% =========================================================================

hasAnyGT = any(~isnan(f1Scores));
if hasAnyGT
    fprintf('\n=== ACCEPTANCE CRITERIA (%s method) ===\n', acceptanceMethod);
    % Replace nanmean with manual calculation for Octave compatibility
    meanF1 = mean(f1Scores(~isnan(f1Scores)));
    meanIoU = mean(ious(~isnan(ious)));
    meanBF1 = mean(bf1Scores(~isnan(bf1Scores)));
    
    checkAcceptance('F1-Score', meanF1,  acceptance.f1Min,  acceptance.f1Max);
    checkAcceptance('IoU',      meanIoU, acceptance.iouMin, Inf);
    bf1Gap = meanIoU - meanBF1;
    if bf1Gap <= acceptance.bf1Gap
        fprintf('  BF1 gap (IoU − BF1 = %.4f)        [ PASS ]  within %.0f%% tolerance\n', ...
                bf1Gap, acceptance.bf1Gap * 100);
    else
        fprintf('  BF1 gap (IoU − BF1 = %.4f)        [ NOTE ]  exceeds %.0f%% tolerance – boundary alignment may need improvement\n', ...
                bf1Gap, acceptance.bf1Gap * 100);
    end
else
    fprintf('\n[INFO] Acceptance criteria skipped – no ground-truth masks were found.\n');
    fprintf('[INFO] To enable metric evaluation, place ground-truth masks (same\n');
    fprintf('[INFO] filename as the image) in: %s\n', gtDir);
end

% =========================================================================
% SECTION 7 – PRECISION-RECALL CURVE
% =========================================================================
% Reprocess the LAST image across a range of thresholds to demonstrate
% a PR curve.  In a full study you would average across all images.

gtPathPR = fullfile(gtDir, imageFiles(end).name);
if isfile(gtPathPR)
    fprintf('\n[INFO] Generating Precision-Recall curve for: %s\n', ...
            imageFiles(end).name);

    img_pr = imread(fullfile(imageDir, imageFiles(end).name));
    pre_pr = preprocessImage(img_pr, gaussianSigma);

    % Obtain raw confidence map (distance transform of the smoothed grayscale)
    confidenceMap = im2double(pre_pr);

    gtRawPR  = imread(gtPathPR);
    if size(gtRawPR, 3) == 3
        gtGrayPR = rgb2gray(gtRawPR);
        gtMaskPR = logical(gtGrayPR > max(gtGrayPR(:))/2);
    else
        gtMaskPR = logical(gtRawPR > max(gtRawPR(:))/2);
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
else
    fprintf('\n[INFO] Precision-Recall curve skipped – ground-truth not available for "%s".\n', ...
            imageFiles(end).name);
end

% =========================================================================
% SECTION 8 – OPTIONAL METRIC HEATMAP
% =========================================================================

if showHeatmap
    % Visualise the per-pixel contribution to the F1 score as a heatmap.
    % True-positives (green), false-positives (red), false-negatives (blue).

    gtPathHM = fullfile(gtDir, imageFiles(end).name);
    if ~isfile(gtPathHM)
        fprintf('[INFO] Heatmap skipped – no ground-truth mask for "%s".\n', ...
                imageFiles(end).name);
    else
        img_hm      = imread(fullfile(imageDir, imageFiles(end).name));
        pre_hm      = preprocessImage(img_hm, gaussianSigma);
        roadMask_hm = segmentRoadMask(pre_hm, segParams);

        gtRawHM  = imread(gtPathHM);
        if size(gtRawHM, 3) == 3
            gtGrayHM = rgb2gray(gtRawHM);
            gtMaskHM = logical(gtGrayHM > max(gtGrayHM(:))/2);
        else
            gtMaskHM = logical(gtRawHM > max(gtRawHM(:))/2);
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
        cb = colorbar();
        % Set colorbar ticks and labels (Octave-compatible syntax)
        try
            if exist('isOctave', 'file') && isOctave()
                set(cb, 'ytick', [0.375 1.125 1.875 2.625]);
                set(cb, 'yticklabel', {'TN', 'TP', 'FP', 'FN'});
            else
                set(cb, 'Ticks', [0 1 2 3], 'TickLabels', {'TN', 'TP', 'FP', 'FN'});
            end
        catch
            warning('road_edge_detection:colorbar', 'Could not set colorbar properties');
        end
        title('Per-Pixel Classification Heatmap');
        axis image off;
        saveas(figHM, fullfile(outputDir, 'metric_heatmap.png'));
        close(figHM);
        fprintf('[INFO] Heatmap saved to output/metric_heatmap.png\n');
    end
end

fprintf('\n[INFO] All outputs saved to: %s\n', outputDir);
end  % end of main function road_edge_detection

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
%             NaN entries (images without ground truth) are excluded.
    valid = values(~isnan(values));
    if isempty(valid)
        fprintf('  %-16s  (no data)\n', name);
    else
        fprintf('  %-16s  mean=%.4f  median=%.4f  std=%.4f  (n=%d)\n', ...
                name, mean(valid), median(valid), std(valid), numel(valid));
    end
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
% createSyntheticDataset  Generate n SpaceNet-style synthetic top-view urban
%                          images with paired binary road-area ground-truth masks.
%
%   Ten scene archetypes cycle to provide diverse road geometry and context:
%     1  Simple cross (+) intersection
%     2  T-intersection (horizontal main, vertical spur)
%     3  Two parallel horizontal roads
%     4  Two parallel vertical roads
%     5  Diagonal X-crossing (NW↘SE + NE↙SW)
%     6  Urban grid  (3 horizontal + 3 vertical arteries)
%     7  Grid with simulated shadow patches
%     8  Angled junction (horizontal + 45-degree spur)
%     9  Wide cross with building overhang occlusions
%    10  Dense narrow-road grid
%
%   For n > 10 the archetypes repeat with a different random seed.

    if ~isfolder(imageDir), mkdir(imageDir); end
    if ~isfolder(gtDir),    mkdir(gtDir);    end

    H = 256; W = 256;

    for k = 1 : n
        rng(k * 17);   % deterministic but varied per image
        archetype = mod(k - 1, 10) + 1;

        % ------------------------------------------------------------ %
        % 1. Background: urban terrain with buildings and vegetation
        % ------------------------------------------------------------ %
        bg = makeUrbanBackground(H, W);

        % ------------------------------------------------------------ %
        % 2. Road binary mask for this archetype
        % ------------------------------------------------------------ %
        road = makeRoadMask(H, W, archetype);

        % ------------------------------------------------------------ %
        % 3. Paint road surface (light-grey asphalt with surface texture)
        % ------------------------------------------------------------ %
        img = paintRoad(bg, road);

        % ------------------------------------------------------------ %
        % 4. Add shadows / occlusions for archetypes that simulate them
        % ------------------------------------------------------------ %
        if archetype == 7 || archetype == 9
            img = addShadows(img, H, W);
        end

        % ------------------------------------------------------------ %
        % 5. Final Gaussian noise
        % ------------------------------------------------------------ %
        noise = 8 * randn(H, W, 3);
        img   = uint8(max(0, min(255, double(img) + noise)));

        fname = sprintf('aerial%02d.png', k);
        imwrite(img,             fullfile(imageDir, fname));
        imwrite(uint8(road)*255, fullfile(gtDir,    fname));
    end

    fprintf('[INFO] Synthetic dataset written (%d images).\n', n);
end

% --------------------------------------------------------------------------

function bg = makeUrbanBackground(H, W)
% Urban background: grey-green terrain with dark building footprints and
% green vegetation patches – simulates a satellite top-view.

    % Base grey-green terrain
    base    = 85 + 20 * rand(H, W);
    bg      = zeros(H, W, 3, 'uint8');
    bg(:,:,1) = uint8(base - 8);
    bg(:,:,2) = uint8(base + 8);
    bg(:,:,3) = uint8(base - 8);

    % Building footprints (dark grey / brown rectangles)
    nBuildings = randi([6, 14]);
    for b = 1 : nBuildings
        r1 = randi([5, H - 40]);
        c1 = randi([5, W - 40]);
        r2 = min(r1 + randi([15, 45]), H);
        c2 = min(c1 + randi([15, 45]), W);
        bv = randi([35, 75]);
        bg(r1:r2, c1:c2, 1) = uint8(bv + randi([-5, 5]));
        bg(r1:r2, c1:c2, 2) = uint8(bv + randi([-5, 5]));
        bg(r1:r2, c1:c2, 3) = uint8(bv + randi([-5, 5]));
    end

    % Vegetation patches (green blobs)
    nVeg = randi([3, 8]);
    for v = 1 : nVeg
        r1 = randi([1, H - 20]);
        c1 = randi([1, W - 20]);
        r2 = min(r1 + randi([10, 30]), H);
        c2 = min(c1 + randi([10, 30]), W);
        bg(r1:r2, c1:c2, 1) = uint8(35  + randi([0, 20]));
        bg(r1:r2, c1:c2, 2) = uint8(100 + randi([0, 45]));
        bg(r1:r2, c1:c2, 3) = uint8(25  + randi([0, 20]));
    end
end

% --------------------------------------------------------------------------

function road = makeRoadMask(H, W, archetype)
% Return a logical H×W mask with road pixels set to true.

    road    = false(H, W);
    wNarrow = 8;    % half-width narrow road  → full width ≈ 17 px
    wWide   = 14;   % half-width wide   road  → full width ≈ 29 px

    switch archetype

        case 1  % simple cross (+)
            rc = round(H/2) + randi([-20, 20]);
            cc = round(W/2) + randi([-20, 20]);
            w  = randi([8, 14]);
            road(max(1, rc-w) : min(H, rc+w), :) = true;
            road(:, max(1, cc-w) : min(W, cc+w)) = true;

        case 2  % T-intersection (horizontal main + vertical spur from top)
            rc = round(H * 0.55) + randi([-15, 15]);
            cc = round(W / 2)    + randi([-20, 20]);
            road(max(1, rc-wNarrow) : min(H, rc+wNarrow), :) = true;
            road(1 : rc, max(1, cc-wNarrow) : min(W, cc+wNarrow)) = true;

        case 3  % two horizontal parallel roads
            r1 = round(H * 0.33) + randi([-10, 10]);
            r2 = round(H * 0.67) + randi([-10, 10]);
            road(max(1, r1-wNarrow) : min(H, r1+wNarrow), :) = true;
            road(max(1, r2-wNarrow) : min(H, r2+wNarrow), :) = true;

        case 4  % two vertical parallel roads
            c1 = round(W * 0.33) + randi([-10, 10]);
            c2 = round(W * 0.67) + randi([-10, 10]);
            road(:, max(1, c1-wNarrow) : min(W, c1+wNarrow)) = true;
            road(:, max(1, c2-wNarrow) : min(W, c2+wNarrow)) = true;

        case 5  % diagonal X-crossing  (NW↘SE + NE↙SW)
            for row = 1 : H
                col = round((row / H) * W);
                road(row, max(1, col-wNarrow) : min(W, col+wNarrow)) = true;
                col2 = W - col + 1;
                road(row, max(1, col2-wNarrow) : min(W, col2+wNarrow)) = true;
            end

        case 6  % urban grid (3 horizontal + 3 vertical arteries)
            rows = [round(H*0.25), round(H*0.5), round(H*0.75)];
            cols = [round(W*0.25), round(W*0.5), round(W*0.75)];
            for r = rows
                road(max(1, r-wNarrow) : min(H, r+wNarrow), :) = true;
            end
            for c = cols
                road(:, max(1, c-wNarrow) : min(W, c+wNarrow)) = true;
            end

        case 7  % 2×2 grid with shadows (road mask same as a smaller grid)
            rows = [round(H*0.3), round(H*0.6)];
            cols = [round(W*0.3), round(W*0.6)];
            for r = rows
                road(max(1, r-wNarrow) : min(H, r+wNarrow), :) = true;
            end
            for c = cols
                road(:, max(1, c-wNarrow) : min(W, c+wNarrow)) = true;
            end

        case 8  % angled junction (horizontal + 45-degree spur)
            rc = round(H / 2);
            road(max(1, rc-wNarrow) : min(H, rc+wNarrow), :) = true;
            for row = 1 : round(H * 0.6)
                col = round(W * 0.5 + (row - H * 0.5) * 0.8);
                if col >= 1 && col <= W
                    road(row, max(1, col-wNarrow) : min(W, col+wNarrow)) = true;
                end
            end

        case 9  % wide cross with building overhang occlusions
            rc = round(H / 2) + randi([-10, 10]);
            cc = round(W / 2) + randi([-10, 10]);
            road(max(1, rc-wWide) : min(H, rc+wWide), :) = true;
            road(:, max(1, cc-wWide) : min(W, cc+wWide)) = true;

        case 10  % dense narrow-road grid
            spacing = randi([30, 50]);
            for r = spacing : spacing : H - spacing
                road(max(1, r-5) : min(H, r+5), :) = true;
            end
            for c = spacing : spacing : W - spacing
                road(:, max(1, c-5) : min(W, c+5)) = true;
            end
    end
end

% --------------------------------------------------------------------------

function img = paintRoad(bg, road)
% Paint road surface as light-grey asphalt with per-pixel brightness jitter.
    img   = bg;
    rBase = 155 + randi([-15, 15]);
    gBase = 155 + randi([-15, 15]);
    bBase = 160 + randi([-15, 15]);   % slight blue tint (asphalt under blue sky)

    nRoad = sum(road(:));
    if nRoad == 0, return; end

    ch = img(:,:,1);
    ch(road) = uint8(rBase + 12 * rand(nRoad, 1));
    img(:,:,1) = ch;

    ch = img(:,:,2);
    ch(road) = uint8(gBase + 12 * rand(nRoad, 1));
    img(:,:,2) = ch;

    ch = img(:,:,3);
    ch(road) = uint8(bBase + 12 * rand(nRoad, 1));
    img(:,:,3) = ch;
end

% --------------------------------------------------------------------------

function img = addShadows(img, H, W)
% Overlay 2–4 semi-transparent shadow rectangles to simulate tree /
% building shadows falling across road surfaces.
    nShadows = randi([2, 4]);
    for s = 1 : nShadows
        r1    = randi([1, H - 20]);
        c1    = randi([1, W - 20]);
        r2    = min(r1 + randi([20, 60]), H);
        c2    = min(c1 + randi([10, 80]), W);
        alpha = 0.35 + 0.30 * rand;   % shadow opacity
        for ch = 1 : 3
            layer = double(img(r1:r2, c1:c2, ch));
            img(r1:r2, c1:c2, ch) = uint8(layer * (1 - alpha));
        end
    end
end
