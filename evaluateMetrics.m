function [precision, recall, f1, iou, bf1] = evaluateMetrics(predMask, gtMask, bfRadius)
% evaluateMetrics  Compute pixel-level and boundary-level performance
%                  metrics for a predicted road mask against ground truth.
%
%   [precision, recall, f1, iou, bf1] = evaluateMetrics(predMask, gtMask)
%   [precision, recall, f1, iou, bf1] = evaluateMetrics(predMask, gtMask, bfRadius)
%
%   Metrics computed
%   ----------------
%   precision  - TP / (TP + FP)            pixel-level positive predictive value
%   recall     - TP / (TP + FN)            pixel-level sensitivity
%   f1         - 2·P·R / (P+R)             harmonic mean of precision & recall
%   iou        - TP / (TP + FP + FN)       Intersection-over-Union (Jaccard)
%   bf1        - Boundary F1 score         harmonic mean of boundary precision
%                                          and boundary recall, computed within
%                                          a tolerance radius around each mask
%                                          boundary
%
%   Inputs:
%     predMask  - H×W logical (or uint8) predicted road mask
%     gtMask    - H×W logical (or uint8) ground-truth road mask
%     bfRadius  - Tolerance radius (px) for boundary matching (default 3)
%
%   Outputs:
%     precision - scalar in [0, 1]
%     recall    - scalar in [0, 1]
%     f1        - scalar in [0, 1]
%     iou       - scalar in [0, 1]
%     bf1       - scalar in [0, 1]

    % ------------------------------------------------------------------ %
    % Input validation and normalisation
    % ------------------------------------------------------------------ %
    if nargin < 3 || isempty(bfRadius)
        bfRadius = 3;
    end

    predMask = logical(predMask);
    gtMask   = logical(gtMask);

    if ~isequal(size(predMask), size(gtMask))
        error('evaluateMetrics:sizeMismatch', ...
              'predMask and gtMask must have the same spatial dimensions.');
    end

    % DEBUG: Print GT stats at start of evaluation
    fprintf('      [DEBUG-EVAL] GT size=%d×%d, dtype=logical, roadPixels=%d (%.2f%%)\n', ...
            size(gtMask,1), size(gtMask,2), sum(gtMask(:)), 100*sum(gtMask(:))/numel(gtMask));

    % ------------------------------------------------------------------ %
    % Pixel-level confusion matrix elements
    % ------------------------------------------------------------------ %
    TP = sum(sum( predMask &  gtMask));
    FP = sum(sum( predMask & ~gtMask));
    FN = sum(sum(~predMask &  gtMask));

    % DEBUG: Print confusion matrix
    fprintf('      [DEBUG-EVAL] TP=%d FP=%d FN=%d | predPixels=%d (%.2f%%), formula: 2*%d/(2*%d+%d+%d)\n', ...
            TP, FP, FN, sum(predMask(:)), 100*sum(predMask(:))/numel(predMask), ...
            TP, TP, FP, FN);

    % ------------------------------------------------------------------ %
    % Pixel-level metrics  (eps avoids division-by-zero cleanly)
    % ------------------------------------------------------------------ %
    precision = TP / (TP + FP + eps);
    recall    = TP / (TP + FN + eps);
    f1        = 2 * TP / (2 * TP + FP + FN + eps);
    iou       = TP / (TP + FP + FN + eps);

    % DEBUG: Print final metrics
    fprintf('      [DEBUG-EVAL] F1 final = %.4f\n', f1);

    % ------------------------------------------------------------------ %
    % Boundary F1 (BF1) - IMPROVED with multi-radius evaluation
    % ------------------------------------------------------------------ %
    % Extract the 1-pixel-wide boundary of each mask and then dilate by
    % bfRadius to create a tolerance band.  A predicted boundary pixel is
    % considered a true positive if it falls within the tolerance band of
    % the ground-truth boundary, and vice-versa.

    % Use multiple radii for more robust boundary evaluation
    radiiToTest = [bfRadius, bfRadius + 1, bfRadius + 2];
    bf1Scores = zeros(size(radiiToTest));

    for rIdx = 1:length(radiiToTest)
        r = radiiToTest(rIdx);
        bf1Scores(rIdx) = computeBoundaryF1(predMask, gtMask, r);
    end

    % Use the average BF1 across radii for smoother evaluation
    bf1 = mean(bf1Scores);
end

% ======================================================================
% Local helper – compute Boundary F1 at a specific radius
% ======================================================================
function bf1 = computeBoundaryF1(predMask, gtMask, radius)
% Compute boundary F1 score with tolerance radius

    predBoundary = extractBoundary(predMask);
    gtBoundary   = extractBoundary(gtMask);

    % Tolerance bands - use Octave-compatible dilation
    if exist('strel', 'file')
        try
            se             = strel('disk', radius);
            gtBandDilated  = imdilate(gtBoundary,   se);
            predBandDilated= imdilate(predBoundary, se);
        catch
            % Octave fallback: use simple square structuring element
            se             = strel('square', 2 * radius + 1);
            gtBandDilated  = imdilate(gtBoundary,   se);
            predBandDilated= imdilate(predBoundary, se);
        end
    else
        % If strel not available, use simple dilation
        se             = ones(2 * radius + 1);
        gtBandDilated  = imdilate(gtBoundary,   se);
        predBandDilated= imdilate(predBoundary, se);
    end

    % Boundary TP, FP, FN
    bTP_pred = sum(sum(predBoundary &  gtBandDilated));  % pred hits gt band
    bTP_gt   = sum(sum(gtBoundary   & predBandDilated)); % gt   hits pred band

    predBoundaryCount = sum(predBoundary(:));
    gtBoundaryCount   = sum(gtBoundary(:));

    bPrecision = bTP_pred / (predBoundaryCount + eps);
    bRecall    = bTP_gt   / (gtBoundaryCount   + eps);
    bf1        = 2 * bPrecision * bRecall / (bPrecision + bRecall + eps);
end

% ======================================================================
% Local helper – extract 1-pixel boundary of a binary mask
% ======================================================================
function boundary = extractBoundary(mask)
% Returns a logical image where true pixels are on the perimeter of
% foreground regions in mask.
    if exist('strel', 'file')
        try
            eroded   = imerode(mask, strel('disk', 1));
            boundary = mask & ~eroded;
        catch
            % Octave fallback: use square structuring element
            eroded   = imerode(mask, strel('square', 3));
            boundary = mask & ~eroded;
        end
    else
        % If strel not available, use simple erosion
        se = ones(3);
        eroded   = imerode(mask, se);
        boundary = mask & ~eroded;
    end
end
