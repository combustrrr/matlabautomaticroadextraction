function debug_image2_analysis()
% debug_image2_analysis.m
%
% Isolate Image 2 processing to compare GA fitness vs final F1 evaluation
% Prints detailed ground truth and prediction statistics at each stage

close all; clc;

% Load Octave packages
try
    pkg load image;
    pkg load statistics;
catch
    warning('Some packages not available');
end

% =========================================================================
% SETUP
% =========================================================================
datasetDir = fullfile(pwd, 'dataset');
imageDir   = fullfile(datasetDir, 'images');
gtDir      = fullfile(datasetDir, 'gt');

% Load Image 2 specifically
imgFile = 'satImage_002.png';
imgPath = fullfile(imageDir, imgFile);
gtPath  = fullfile(gtDir, imgFile);

fprintf('\n╔════════════════════════════════════════════════════════╗\n');
fprintf('║  DEBUG: Image 2 (satImage_002.png) Analysis           ║\n');
fprintf('╚════════════════════════════════════════════════════════╝\n\n');

% =========================================================================
% LOAD RAW DATA
% =========================================================================
fprintf('[1] LOADING IMAGE AND GROUND TRUTH\n');
fprintf('─────────────────────────────────────────────────────────\n');

img = imread(imgPath);
fprintf('    Image: size=%d×%d×%d, dtype=%s\n', size(img,1), size(img,2), size(img,3), class(img));

gtRaw = imread(gtPath);
fprintf('    GT raw: size=%d×%d×%d, dtype=%s, min=%d, max=%d\n', ...
        size(gtRaw,1), size(gtRaw,2), size(gtRaw,3), class(gtRaw), ...
        min(gtRaw(:)), max(gtRaw(:)));

% Convert GT to logical (same as road_edge_detection.m does)
if size(gtRaw, 3) == 3
    gtRaw = rgb2gray(gtRaw);
end
if max(gtRaw(:)) > 1
    gtMask = logical(gtRaw > 127);
else
    gtMask = logical(gtRaw > 0.5);
end
fprintf('    GT logical: size=%d×%d, roadPixels=%d (%.2f%%), nonzeroPixels=%d\n\n', ...
        size(gtMask,1), size(gtMask,2), sum(gtMask(:)), 100*sum(gtMask(:))/numel(gtMask), ...
        sum(gtMask(:)));

% Store original GT stats for comparison
gtStats_original.size = size(gtMask);
gtStats_original.roadPixels = sum(gtMask(:));
gtStats_original.roadPercent = 100*sum(gtMask(:))/numel(gtMask);

% =========================================================================
% STAGE 1: Run GA OPTIMIZATION
% =========================================================================
fprintf('[2] RUNNING GA OPTIMIZATION (with fitted debug output)\n');
fprintf('─────────────────────────────────────────────────────────\n');

% GA config (same as road_edge_detection.m)
gaParams.minArea    = 150;
gaParams.closeRadius = 2;
gaParams.popSize    = 40;
gaParams.nGens      = 50;
gaParams.pCross     = 0.85;
gaParams.pMut       = 0.20;
gaParams.mutSigma   = 0.10;
gaParams.eliteK     = 4;

fprintf('    [GA] Config: minArea=%d, closeRadius=%d\n', gaParams.minArea, gaParams.closeRadius);
fprintf('    [GA] Running genetic algorithm...\n\n');

[gaMask, bestChrom, ~] = gaOptimizeWeights(img, gtMask, gaParams);

fprintf('\n    [GA] Results:\n');
fprintf('        Optimal weights: sat=%.3f tex=%.3f int=%.3f uni=%.3f lbp=%.3f grad=%.3f  thr=%.3f\n', ...
        bestChrom(1), bestChrom(2), bestChrom(3), ...
        bestChrom(4), bestChrom(5), bestChrom(6), bestChrom(7));
fprintf('        Segmentation: %d road pixels (%.1f%%)\n', ...
        sum(gaMask(:)), 100*sum(gaMask(:))/numel(gaMask));

% Store GA mask stats
gaStats.roadPixels = sum(gaMask(:));
gaStats.roadPercent = 100*sum(gaMask(:))/numel(gaMask);
gaStats.size = size(gaMask);

% =========================================================================
% STAGE 2: Evaluate GA Mask
% =========================================================================
fprintf('\n[3] FINAL EVALUATION ON GA MASK (with fitted debug output)\n');
fprintf('─────────────────────────────────────────────────────────\n');
fprintf('    [EVAL] Calling evaluateMetrics(gaMask, gtMask, bfRadius=3)\n\n');

[p, r, f1_final, iouVal, bf1] = evaluateMetrics(gaMask, gtMask, 3);

fprintf('\n    [EVAL] Final metrics:\n');
fprintf('        Precision: %.4f\n', p);
fprintf('        Recall:    %.4f\n', r);
fprintf('        F1-Score:  %.4f\n', f1_final);
fprintf('        IoU:       %.4f\n', iouVal);
fprintf('        BF1:       %.4f\n\n', bf1);

% =========================================================================
% COMPARISON & ANALYSIS
% =========================================================================
fprintf('[4] CROSS-STAGE COMPARISON\n');
fprintf('─────────────────────────────────────────────────────────\n');

fprintf('    Ground Truth Stats (should be IDENTICAL in both contexts):\n');
fprintf('        Original:        size=%d×%d, roadPixels=%d (%.2f%%)\n', ...
        gtStats_original.size(1), gtStats_original.size(2), ...
        gtStats_original.roadPixels, gtStats_original.roadPercent);

fprintf('\n    GA Segmentation Stats:\n');
fprintf('        GA mask:         size=%d×%d, roadPixels=%d (%.2f%%)\n', ...
        gaStats.size(1), gaStats.size(2), gaStats.roadPixels, gaStats.roadPercent);

fprintf('\n    Final Evaluation Result:\n');
fprintf('        F1 = %.4f (from evaluateMetrics)\n', f1_final);

% =========================================================================
% KEY DIAGNOSTIC CHECKS
% =========================================================================
fprintf('\n[5] DIAGNOSTIC CHECKS\n');
fprintf('─────────────────────────────────────────────────────────\n');

% Check 1: Size mismatch?
if ~isequal(size(gaMask), size(gtMask))
    fprintf('    [ERROR] Size mismatch: GA=%d×%d vs GT=%d×%d\n', ...
            size(gaMask,1), size(gaMask,2), size(gtMask,1), size(gtMask,2));
else
    fprintf('    [OK] Sizes match: %d×%d\n', size(gaMask,1), size(gaMask,2));
end

% Check 2: GT empty check
if ~any(gtMask(:))
    fprintf('    [ERROR] GT mask is completely empty!\n');
else
    fprintf('    [OK] GT mask contains %d road pixels\n', sum(gtMask(:)));
end

% Check 3: Predicted mask empty check
if ~any(gaMask(:))
    fprintf('    [ERROR] Predicted GA mask is completely empty!\n');
else
    fprintf('    [OK] Predicted mask contains %d road pixels\n', sum(gaMask(:)));
end

% Check 4: Manual F1 calculation to verify
tp_manual = sum(sum(gaMask & gtMask));
fp_manual = sum(sum(gaMask & ~gtMask));
fn_manual = sum(sum(~gaMask & gtMask));
f1_manual = 2 * tp_manual / (2 * tp_manual + fp_manual + fn_manual + eps);
fprintf('    [CHECK] Manual F1 calculation: TP=%d, FP=%d, FN=%d => F1=%.4f\n', ...
        tp_manual, fp_manual, fn_manual, f1_manual);

if abs(f1_manual - f1_final) > 1e-4
    fprintf('    [WARNING] Manual F1 (%.4f) differs from returned F1 (%.4f)!\n', ...
            f1_manual, f1_final);
else
    fprintf('    [OK] Manual and returned F1 match\n');
end

% =========================================================================
% SUMMARY
% =========================================================================
fprintf('\n╔════════════════════════════════════════════════════════╗\n');
fprintf('║  SUMMARY                                               ║\n');
fprintf('╚════════════════════════════════════════════════════════╝\n\n');
fprintf('Ground Truth: %d road pixels (%.2f%%) in %d×%d image\n', ...
        gtStats_original.roadPixels, gtStats_original.roadPercent, ...
        gtStats_original.size(1), gtStats_original.size(2));
fprintf('GA Prediction: %d road pixels (%.2f%%) in %d×%d image\n', ...
        gaStats.roadPixels, gaStats.roadPercent, ...
        gaStats.size(1), gaStats.size(2));
fprintf('Final F1 Score: %.4f\n\n', f1_final);

if f1_final < 0.1
    fprintf('[!!!] CRITICAL: F1 score is suspiciously low (<0.1)\n');
    fprintf('     Possible causes:\n');
    fprintf('     - GT mismatch: GA sees different GT than final eval\n');
    fprintf('     - Preprocessing mismatch: GA gets different preprocessed image\n');
    fprintf('     - Morphological ops mismatch: different minArea or closeRadius\n');
    fprintf('     - Threshold mismatch: GA uses different decision threshold\n');
end

end
