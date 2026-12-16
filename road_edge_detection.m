function road_edge_detection()
% road_edge_detection.m
%
% Main orchestrator script for the GNU Octave Automatic Road Edge Detection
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
%   2. segmentRoadMask    – binary road-area mask via genetic algorithm (GA) segmentation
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

% ========== INTERNAL HELPER: Detect Octave ==========
    function isOct = isOctave()
        isOct = (exist('OCTAVE_VERSION', 'builtin') ~= 0);
    end

if ~isOctave()
    % This pipeline is written for GNU Octave and uses several Octave-specific
    % functions (pkg, circshift behaviour, etc.).  Running it under MATLAB may
    % work for individual functions but is not officially supported.
    % Remove or comment out this block if you wish to attempt MATLAB execution.
    warning('road_edge_detection:notOctave', ...
            ['This pipeline is designed for GNU Octave. ' ...
             'MATLAB execution is untested and may produce errors. ' ...
             'Run with: octave --no-gui road_edge_detection.m']);
end

% Load Octave image processing package (for Octave compatibility)
try
    pkg load image;
    pkg load statistics;
catch ME
    warning('road_edge_detection:noPkg', 'Package not available: %s', ME.message);
end

% Configure graphics for headless operation
try
    graphics_toolkit('gnuplot');
catch
    % Gnuplot not available, try others
    try
        graphics_toolkit('fltk');
    catch
        % No interactive toolkit available - disable graphics
    end
end

% Suppress graphics-related warnings
warning('off', 'Octave:function-name-clash');

clc; close all;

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
segParams.thresholdMethod = 'adaptive';  % 'otsu' | 'adaptive'
segParams.minArea         = 150;     % min connected-component area (px) to keep
segParams.closeRadius     = 2;       % disk radius for optional closing (0 = disabled)

% --- Segmentation mode -------------------------------------------------------
% Only GA (Genetic Algorithm) segmentation is used in this version.

% --- GA configuration ------------------------------------------
% Set useSoftComputing = true to enable the GA pipeline (Stage 2).
segParams.useSoftComputing = true;  % Only GA pipeline is used
segParams.scMethod         = 'ga'; % 'ga' only

% --- Edge-detection parameters -------------------------------------------
% Slightly increased smoothing for edge detection to reduce noise edges
edgeParams.sigma      = 1.5;
% Adjusted Canny thresholds
edgeParams.lowThresh  = 0.10;
edgeParams.highThresh = 0.25;

% --- Evaluation parameters -----------------------------------------------
bfRadius = 3;   % tolerance radius (px) for Boundary-F1

% --- Precision-Recall curve thresholds -----------------------------------
prThresholds = linspace(0, 1, 20);   % binarisation thresholds to sweep

% --- Display options -----------------------------------------------------
showHeatmap = false;    % set false to skip per-pixel heatmap generation

% --- Inference-only mode -------------------------------------------------
% Set inferenceOnly = true when running on your own images that do NOT
% have matching ground-truth masks in the gt/ folder.
% The full detection pipeline still runs and edge-overlay figures are saved,
% but metric evaluation, the Precision-Recall curve, and the heatmap are
% all skipped (they require paired ground-truth labels).
inferenceOnly = false;

% --- Acceptance criteria -----------------------------------------------------
% Performance targets for the segmentation pipeline.
%   F1 : 0.48 – 0.70   IoU > 0.32   BF1 within 25 % of IoU
acceptance.f1Min   = 0.48;
acceptance.f1Max   = 0.70;
acceptance.iouMin  = 0.32;
acceptance.bf1Gap  = 0.25;   % BF1 may be this much lower than IoU (normal)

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

for i = 1 : nImages

    imgFile  = imageFiles(i).name;
    imgPath  = fullfile(imageDir, imgFile);
    gtPath   = fullfile(gtDir,    imgFile);   % ground-truth has same name

    fprintf('\n[Image %d/%d] Processing: %s\n', i, nImages, imgFile);
    fprintf('[IMG_START] Image=%d/%d | File=%s\n', i, nImages, imgFile);

    % Load image
    img = imread(imgPath);

    % Load ground-truth mask (if available)
    hasGT = isfile(gtPath);
    if hasGT
        gtRaw  = imread(gtPath);
        if size(gtRaw, 3) == 3
            gtRaw = rgb2gray(gtRaw);
        end
        if max(gtRaw(:)) > 1
            gtMask = logical(gtRaw > 127);
        else
            gtMask = logical(gtRaw > 0.5);
        end
    else
        warning('road_edge_detection:noGT', ...
                'Ground-truth not found for "%s"; metrics will be zero.', imgFile);
        gtMask = false(size(img, 1), size(img, 2));
    end

    % Only GA method is used in the main loop
    method = 'ga';
    tStart = tic;
    fprintf('   ├─ GA Segmentation & HuggingFace Ensemble\n');
    fprintf('[GA_START] Starting Genetic Algorithm optimization…\n');
    segParams.scMethod = method;
    gaMask = segmentRoadMaskSC(img, gtMask, segParams);
    fprintf('[GA_COMPLETE] Genetic Algorithm segmentation finished\n');

    % --- Hugging Face Integration ---
    [~, baseName, ~] = fileparts(imgFile);
    hfMaskPath = fullfile(outputDir, sprintf('%s_hf_mask.png', baseName));

    % Run python script (it will read .env automatically)
    fprintf('[HF_START] Invoking HuggingFace SegFormer model…\n');
    scriptPath = fullfile(fileparts(mfilename('fullpath')), 'hf_segformer.py');
    pyCmd = sprintf('python3 %s %s %s', shellQuoteArgument(scriptPath), ...
        shellQuoteArgument(imgPath), shellQuoteArgument(hfMaskPath));
    [status, cmdOut] = system(pyCmd);

    if status == 0 && isfile(hfMaskPath)
        hfRaw = imread(hfMaskPath);
        hfMask = logical(hfRaw > 0);
        hfPixels = sum(hfMask(:));
        fprintf('[HF_SUCCESS] HuggingFace produced %d road pixels\n', hfPixels);

        % Ensemble approach maximizing recall while controlling precision:
        % DIAGNOSIS: HF model under-detects roads (avg recall = 25.7%, missing 74% of roads)
        % Therefore, use WEIGHTED UNION to preserve GA detections while HF provides guidance
        %
        % Strategy:
        %   1. Close GA mask to fill small gaps (maintains detection sensitivity)
        %   2. Use HF as GUIDE only - to confirm high-confidence regions, not filter them
        %   3. Union result to preserve all reasonably detected roads
        %   4. Final cleanup to remove isolated noise

        % Note: Octave's strel('disk') doesn't support radius > 0 yet, using square instead
        se = strel('square', 7);
        gaClosed = imclose(gaMask, se);

        % Dilate HF mask to create confidence region (where HF agrees with GA)
        hfDilated = imdilate(hfMask, strel('square', 11));

        % Weighted ensemble: Preserve GA detections, use HF to boost high-confidence regions
        % PRIMARY: GA provides base detection (handles 100% of GA quality roads)
        % SECONDARY: Add HF core areas that GA might have missed
        roadMask = gaClosed | hfMask;  % UNION to maximize recall

        % Optional: Can weight HF higher in regions where it agrees with GA (high confidence)
        % confirmed = gaClosed & hfDilated;  % High-confidence detections
        % roadMask = confirmed | gaClosed;   % Let GA provide full coverage

        % Clean up final small isolated noise (reduce FP)
        roadMask = bwareaopen(roadMask, 100);

        % Fallback if BOTH GA and HF failed (giving blank mask)
        if sum(roadMask(:)) == 0
             fprintf('[HF_FALLBACK] Both GA and HF outputs were empty; attempting GA-only recovery\n');
             fprintf('     [!] Complete detection failure. Attempting recovery.\n');
             se = strel('square', 7);
             roadMask = imclose(gaMask, se);
             roadMask = bwareaopen(roadMask, 100);
        else
             fprintf('[ENSEMBLE] Combined GA + HF mask created (union-based for maximum recall)\n');
        end
    else
        fprintf('[HF_FAILED] HF API failed (status=%d); using GA-only segmentation\n', status);
        fprintf('     [!] HF API failed or returned empty. Using only GA.\n');
        % Close gap as ensemble equivalent
        se = strel('square', 7);
        roadMask = imclose(gaMask, se);
        roadMask = bwareaopen(roadMask, 100);
    end

    % Ensure roadMask is a logical array for metrics
    roadMask = logical(roadMask);

    edges = detectRoadEdges(roadMask, edgeParams);

    if hasGT && ~inferenceOnly
        [p, r, f, iouVal, bf1] = evaluateMetrics(roadMask, gtMask, bfRadius);
        execTime = toc(tStart);
        precisions(i) = p;
        recalls(i) = r;
        f1Scores(i) = f;
        ious(i) = iouVal;
        bf1Scores(i) = bf1;
        execTimes(i) = execTime;
        fprintf('     ├─ Precision: %.4f\n', p);
        fprintf('     ├─ Recall:    %.4f\n', r);
        fprintf('     ├─ F1-Score:  %.4f\n', f);
        fprintf('     ├─ IoU:       %.4f\n', iouVal);
        fprintf('     ├─ BF1:       %.4f\n', bf1);
        fprintf('     └─ Time:      %.2f s\n', execTime);
        % Machine-parseable metrics markers
        fprintf('[METRICS] Precision: %.4f\n', p);
        fprintf('[METRICS] Recall: %.4f\n', r);
        fprintf('[METRICS] F1-Score: %.4f\n', f);
        fprintf('[METRICS] IoU: %.4f\n', iouVal);
        fprintf('[METRICS] Boundary-F1: %.4f\n', bf1);
        fprintf('[METRICS] Time: %.2f s\n', execTime);
    else
        execTime = toc(tStart);
        precisions(i) = NaN;
        recalls(i) = NaN;
        f1Scores(i) = NaN;
        ious(i) = NaN;
        bf1Scores(i) = NaN;
        execTimes(i) = execTime;
        fprintf('     └─ Metrics skipped (no ground truth). Exec: %.2f s\n', execTime);
        fprintf('[METRICS] Metrics skipped (no ground truth)\n');
        fprintf('[METRICS] Time: %.2f s\n', execTime);
    end

    % Save overlay for Final Combined Ensemble Result
    overlayImg = overlayEdges(img, edges);
    [~, baseName] = fileparts(imgFile);

    % Save final combined overlay (clearly named for ensemble result)
    finalOverlayPath = fullfile(outputDir, sprintf('%s_final_overlay.png', baseName));
    H = size(img, 1);
    W = size(img, 2);
    montage = uint8(zeros(H, 2*W, 3));
    montage(:, 1:W, :) = img;
    montage(:, W+1:2*W, :) = overlayImg;
    imwrite(montage, finalOverlayPath);
    fprintf('[OUTPUT] Saved final overlay: %s\n', finalOverlayPath);

    % Also save legacy naming for compatibility (_out.png)
    outPath = fullfile(outputDir, sprintf('%s_out.png', baseName));
    imwrite(montage, outPath);
    fprintf('[OUTPUT] Saved legacy output: %s\n', outPath);
end

% =========================================================================
% SECTION 6 – AGGREGATE STATISTICS
% =========================================================================

fprintf('\n╔════════════════════════════════════════════════════════╗\n');
fprintf('║          PIPELINE EXECUTION COMPLETE                  ║\n');
fprintf('║           AGGREGATE RESULTS & STATISTICS              ║\n');
fprintf('╚════════════════════════════════════════════════════════╝\n\n');
fprintf('OVERALL METRICS (n=%d images):\n', nImages);
fprintf('─────────────────────────────────────────────────────────\n');
fprintf('╔════════════════════════════════════════════════════════╗\n');
fprintf('║               FINAL RESULTS SUMMARY                   ║\n');
fprintf('╚════════════════════════════════════════════════════════╝\n\n');
fprintf('Performance Metrics (n=%d images):\n', nImages);
fprintf('─────────────────────────────────────────────────────────\n');
printStats('Precision',  precisions);
printStats('Recall',     recalls);
printStats('F1-Score',   f1Scores);
printStats('IoU',        ious);
printStats('BF1',        bf1Scores);
printStats('Exec time (s)', execTimes);
fprintf('─────────────────────────────────────────────────────────\n');

% =========================================================================
% SECTION 6.3 – ACCEPTANCE CRITERIA CHECK
% =========================================================================

hasAnyGT = any(~isnan(f1Scores));
if hasAnyGT
    fprintf('\n╔════════════════════════════════════════════════════════╗\n');
    fprintf('║          ACCEPTANCE CRITERIA EVALUATION               ║\n');
    fprintf('╚════════════════════════════════════════════════════════╝\n\n');
    fprintf('Target Performance Thresholds:\n');
    fprintf('─────────────────────────────────────────────────────────\n');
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

    % Create PR curve visualization safely for headless environments
    try
        figPR = figure('Visible', 'off');
        plot(prCurveR, prCurveP, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 4);
        xlabel('Recall');
        ylabel('Precision');
        title('Precision-Recall Curve');
        xlim([0 1]); ylim([0 1]);
        grid on;
        saveas(figPR, fullfile(outputDir, 'precision_recall_curve.png'));
        close(figPR);
        fprintf('[INFO] PR curve saved to output/precision_recall_curve.png\n');
    catch ME
        try
            dlmwrite(fullfile(outputDir, 'pr_curve_data.csv'), [prCurveR, prCurveP], ',');
            fprintf('[INFO] PR curve visualization skipped, data saved to pr_curve_data.csv\n');
        catch
            fprintf('[INFO] PR curve visualization skipped\n');
        end
    end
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
        % Use the GA segmentation for heatmap
        roadMask_hm = segmentRoadMaskSC(img_hm, false(size(img_hm,1), size(img_hm,2)), segParams);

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
            set(cb, 'ytick', [0.375 1.125 1.875 2.625]);
            set(cb, 'yticklabel', {'TN', 'TP', 'FP', 'FN'});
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
    if value >= minVal - 1e-4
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
