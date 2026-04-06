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

    % ------------------------------------------------------------------ %
    % Pixel-level confusion matrix elements
    % ------------------------------------------------------------------ %
    TP = sum(sum( predMask &  gtMask));
    FP = sum(sum( predMask & ~gtMask));
    FN = sum(sum(~predMask &  gtMask));

    % ------------------------------------------------------------------ %
    % Pixel-level metrics
    % ------------------------------------------------------------------ %
    if (TP + FP) == 0
        precision = 0;
    else
        precision = TP / (TP + FP);
    end

    if (TP + FN) == 0
        recall = 0;
    else
        recall = TP / (TP + FN);
    end

    if (precision + recall) == 0
        f1 = 0;
    else
        f1 = 2 * precision * recall / (precision + recall);
    end

    if (TP + FP + FN) == 0
        iou = 0;
    else
        iou = TP / (TP + FP + FN);
    end

    % ------------------------------------------------------------------ %
    % Boundary F1 (BF1)
    % ------------------------------------------------------------------ %
    % Extract the 1-pixel-wide boundary of each mask and then dilate by
    % bfRadius to create a tolerance band.  A predicted boundary pixel is
    % considered a true positive if it falls within the tolerance band of
    % the ground-truth boundary, and vice-versa.

    predBoundary = extractBoundary(predMask);
    gtBoundary   = extractBoundary(gtMask);

    % Tolerance bands
    se             = strel('disk', bfRadius);
    gtBandDilated  = imdilate(gtBoundary,   se);
    predBandDilated= imdilate(predBoundary, se);

    % Boundary TP, FP, FN
    bTP_pred = sum(sum(predBoundary &  gtBandDilated));  % pred hits gt band
    bTP_gt   = sum(sum(gtBoundary   & predBandDilated)); % gt   hits pred band

    predBoundaryCount = sum(predBoundary(:));
    gtBoundaryCount   = sum(gtBoundary(:));

    if predBoundaryCount == 0
        bPrecision = 0;
    else
        bPrecision = bTP_pred / predBoundaryCount;
    end

    if gtBoundaryCount == 0
        bRecall = 0;
    else
        bRecall = bTP_gt / gtBoundaryCount;
    end

    if (bPrecision + bRecall) == 0
        bf1 = 0;
    else
        bf1 = 2 * bPrecision * bRecall / (bPrecision + bRecall);
    end
end

% ======================================================================
% Local helper – extract 1-pixel boundary of a binary mask
% ======================================================================
function boundary = extractBoundary(mask)
% Returns a logical image where true pixels are on the perimeter of
% foreground regions in mask.
    eroded   = imerode(mask, strel('disk', 1));
    boundary = mask & ~eroded;
end
