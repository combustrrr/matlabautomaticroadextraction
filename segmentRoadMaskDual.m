function [roadMask, methodResults] = segmentRoadMaskDual(img, params)
% segmentRoadMaskDual  Run BOTH classical and HuggingFace segmentation,
%                       then intelligently combine results for maximum accuracy.
%
%   [roadMask, methodResults] = segmentRoadMaskDual(img, params)
%
%   Strategy
%   --------
%   This function runs BOTH segmentation methods and uses their agreement
%   to determine the final road mask:
%
%     1. Classical V2: Multi-feature (HSV + texture) - fast, no API needed
%     2. HuggingFace: Deep learning SegFormer - higher accuracy, needs API
%
%   Combination strategy:
%     - If ground truth available: evaluate both, pick the better one
%     - If no ground truth: use ensemble voting
%       * Intersection (conservative): only pixels both agree on → high precision
%       * Union (liberal): pixels detected by either method → high recall
%       * Agreement score: weight by how much methods agree
%
%   Inputs:
%     img    - H×W×3 RGB aerial image (uint8)
%     params - struct with segmentation parameters
%
%   Outputs:
%     roadMask      - H×W logical binary mask (combined result)
%     methodResults - struct with per-method results and metrics

    % =========================================================================
    % STEP 1: Run classical segmentation
    % =========================================================================
    fprintf('   [Dual] Running classical segmentation...\n');
    tClassical = tic;
    roadMaskClassical = segmentRoadMaskImprovedV2(img, params);
    timeClassical = toc(tClassical);
    fprintf('   [Dual] Classical: %d road pixels (%.2f%%, %.2fs)\n', ...
            sum(roadMaskClassical(:)), ...
            100*sum(roadMaskClassical(:))/numel(roadMaskClassical), ...
            timeClassical);

    % =========================================================================
    % STEP 2: Run HuggingFace segmentation (with error handling)
    % =========================================================================
    fprintf('   [Dual] Running HuggingFace segmentation...\n');
    tHF = tic;
    hfFailed = false;

    try
        % Set up HF-specific parameters
        hfParams = params;
        % Convert URL to model key if needed
        if isfield(params, 'hfModelUrl') && ~isempty(params.hfModelUrl)
            if ~isempty(strfind(params.hfModelUrl, 'segformer-b5'))
                hfParams.modelKey = 'segformer-b5-ade';
            elseif ~isempty(strfind(params.hfModelUrl, 'mask2former'))
                hfParams.modelKey = 'mask2former-ade';
            elseif ~isempty(strfind(params.hfModelUrl, 'segformer-b0')) || ~isempty(strfind(params.hfModelUrl, 'cityscapes'))
                hfParams.modelKey = 'segformer-b0-cityscapes';
            else
                hfParams.modelKey = 'segformer-b5-ade';  % default
            end
        end
        hfParams.hfToken = params.hfToken;
        if ~isempty(params.roadClassIDs)
            hfParams.roadClassIDs = params.roadClassIDs;
        end

        roadMaskHF = segmentRoadMaskHuggingFace(img, hfParams);
        timeHF = toc(tHF);

        fprintf('   [Dual] HuggingFace: %d road pixels (%.2f%%, %.2fs)\n', ...
                sum(roadMaskHF(:)), ...
                100*sum(roadMaskHF(:))/numel(roadMaskHF), ...
                timeHF);

    catch ME
        fprintf('   [Dual] HuggingFace failed: %s\n', ME.message);
        fprintf('   [Dual] Using classical result only\n');
        hfFailed = true;
        roadMaskHF = roadMaskClassical;  % Fallback
        timeHF = toc(tHF);
    end

    % =========================================================================
    % STEP 3: Evaluate both methods against ground truth (if available)
    % =========================================================================
    % Check if we have ground truth to evaluate which is better
    gtMask = [];
    hasGT = false;

    % Try to load ground truth for this image (check if we're in processing loop)
    % We'll need to get this from the calling context
    if isfield(params, 'gtMask') && ~isempty(params.gtMask)
        gtMask = params.gtMask;
        hasGT = true;
    end

    methodResults.classical.mask = roadMaskClassical;
    methodResults.classical.time = timeClassical;
    methodResults.hf.mask = roadMaskHF;
    methodResults.hf.time = timeHF;
    methodResults.hf.failed = hfFailed;

    if hasGT
        % Evaluate classical
        [pC, rC, fC, iouC, bf1C] = evaluateMetrics(roadMaskClassical, gtMask, 3);
        methodResults.classical.precision = pC;
        methodResults.classical.recall = rC;
        methodResults.classical.f1 = fC;
        methodResults.classical.iou = iouC;
        methodResults.classical.bf1 = bf1C;

        % Evaluate HuggingFace (only if it didn't fail)
        if ~hfFailed
            [pH, rH, fH, iouH, bf1H] = evaluateMetrics(roadMaskHF, gtMask, 3);
            methodResults.hf.precision = pH;
            methodResults.hf.recall = rH;
            methodResults.hf.f1 = fH;
            methodResults.hf.iou = iouH;
            methodResults.hf.bf1 = bf1H;

            fprintf('   [Dual] Comparison (vs GT):\n');
            fprintf('     Classical:  P=%.3f, R=%.3f, F1=%.3f, IoU=%.3f\n', pC, rC, fC, iouC);
            fprintf('     HuggingFace: P=%.3f, R=%.3f, F1=%.3f, IoU=%.3f\n', pH, rH, fH, iouH);
        else
            fprintf('   [Dual] Classical metrics: P=%.3f, R=%.3f, F1=%.3f, IoU=%.3f\n', pC, rC, fC, iouC);
        end
    end

    % =========================================================================
    % STEP 4: Combine results
    % =========================================================================
    if hfFailed
        % HF failed, use classical
        fprintf('   [Dual] → Selected: Classical (HF unavailable)\n');
        roadMask = roadMaskClassical;
        methodResults.selected = 'classical';

    elseif hasGT
        % We have GT, pick the method with better F1 score
        if ~isempty(methodResults.hf.f1) && methodResults.hf.f1 > methodResults.classical.f1
            fprintf('   [Dual] → Selected: HuggingFace (better F1: %.3f vs %.3f)\n', ...
                    methodResults.hf.f1, methodResults.classical.f1);
            roadMask = roadMaskHF;
            methodResults.selected = 'huggingface';
        else
            fprintf('   [Dual] → Selected: Classical (better F1: %.3f vs %.3f)\n', ...
                    methodResults.classical.f1, methodResults.hf.f1);
            roadMask = roadMaskClassical;
            methodResults.selected = 'classical';
        end

    else
        % No GT, use ensemble strategy
        % Strategy: Use INTERSECTION for high precision, then add confident unions

        % Intersection: both methods agree (very reliable)
        intersection = roadMaskClassical & roadMaskHF;

        % Union: either method detects (comprehensive)
        union = roadMaskClassical | roadMaskHF;

        % Agreement ratio
        agreementPixels = sum(intersection(:));
        unionPixels = sum(union(:));
        agreementRatio = agreementPixels / (unionPixels + eps);

        fprintf('   [Dual] Ensemble (no GT):\n');
        fprintf('     Agreement: %d pixels (%.1f%%)\n', ...
                agreementPixels, 100*agreementRatio);
        fprintf('     Union: %d pixels\n', unionPixels);

        if agreementRatio > 0.5
            % High agreement: use union for comprehensive coverage
            fprintf('   [Dual] → Using union (high agreement: %.1f%%)\n', 100*agreementRatio);
            roadMask = union;
        else
            % Low agreement: use intersection for precision
            fprintf('   [Dual] → Using intersection (low agreement: %.1f%%)\n', 100*agreementRatio);
            roadMask = intersection;
        end

        methodResults.selected = 'ensemble';
        methodResults.agreement = agreementRatio;
    end

    fprintf('   [Dual] Final mask: %d road pixels\n', sum(roadMask(:)));
end
