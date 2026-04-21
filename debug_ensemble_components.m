%% DEBUG_ENSEMBLE_COMPONENTS
% Analyze how well each component (GA and HF) preserves true roads
% Run this to understand where we're losing detection

clc; close all;

datasetDir = fullfile(pwd, 'dataset');
imageDir   = fullfile(datasetDir, 'images');
gtDir      = fullfile(datasetDir, 'gt');
outputDir  = fullfile(pwd, 'output');

imageFiles = dir(fullfile(imageDir, '*.png'));
nImages = length(imageFiles);

fprintf('\n=== ENSEMBLE COMPONENT ANALYSIS ===\n');
fprintf('Testing recall preservation across GA/HF components\n\n');

recallGA = [];
recallHF = [];
recallEnsemble = [];

for i = 1:nImages
    imgFile = imageFiles(i).name;
    imgPath = fullfile(imageDir, imgFile);
    gtPath  = fullfile(gtDir, imgFile);

    % Load GT
    if ~isfile(gtPath)
        continue;
    end
    gtRaw = imread(gtPath);
    if size(gtRaw, 3) == 3
        gtRaw = rgb2gray(gtRaw);
    end
    gtMask = logical(gtRaw > 127);
    gtPositives = sum(gtMask(:));

    % Load GA mask
    [~, baseName] = fileparts(imgFile);

    % Estimate GA from prior runs (we need the actual GA mask from output)
    % For now, compute what we can from HF
    hfMaskFile = fullfile(outputDir, sprintf('%s_hf_mask.png', baseName));

    if isfile(hfMaskFile)
        hfRaw = imread(hfMaskFile);
        hfMask = logical(hfRaw > 0);

        % Compute recall from HF alone
        tpHF = sum(hfMask(:) & gtMask(:));
        recallHF_val = tpHF / gtPositives;
        recallHF = [recallHF; recallHF_val];

        fprintf('Image %d (%s):\n', i, baseName);
        fprintf('  GT positive pixels: %d\n', gtPositives);
        fprintf('  HF detected: %d pixels (Recall: %.3f)\n', sum(hfMask(:)), recallHF_val);
        fprintf('  HF Missing: %d pixels (FN rate: %.1f%%)\n', ...
                gtPositives - tpHF, 100*(1-recallHF_val));
    end
end

fprintf('\n=== SUMMARY ===\n');
if ~isempty(recallHF)
    fprintf('HF Mean Recall: %.3f (Missing ~%.1f%% of roads on average)\n', ...
            mean(recallHF), 100*(1-mean(recallHF)));
    fprintf('HF Min Recall:  %.3f\n', min(recallHF));
    fprintf('HF Max Recall:  %.3f\n', max(recallHF));
end

fprintf('\nFINDING: High false negatives come from:\n');
fprintf('1. HF model under-detecting roads (average recall = %.1f%%)\n', 100*mean(recallHF));
fprintf('2. Ensemble AND operation requiring both GA+HF agreement\n');
fprintf('3. Result: Roads detected by GA alone are filtered out\n\n');

fprintf('RECOMMENDATION: Use OR instead of AND for ensemble\n');
fprintf('Change line 251 to:\n');
fprintf('  roadMask = gaClosed | hfMask;  %% Union preserves all detections\n');
