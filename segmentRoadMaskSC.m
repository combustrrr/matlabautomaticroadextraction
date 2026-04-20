function roadMask = segmentRoadMaskSC(img, gtMask, params)
% segmentRoadMaskSC  Soft-Computing road segmentation dispatcher.
%
%   roadMask = segmentRoadMaskSC(img, gtMask, params)
%
%   Selects and runs one of three Soft Computing segmentation methods
%   (or an ensemble of all three) based on params.scMethod.
%
%   =========================================================================
%   SOFT COMPUTING METHODS AVAILABLE
%   =========================================================================
%
%   'fuzzy'    — Mamdani Fuzzy Inference System (fuzzyRoadSegment.m)
%                Hand-crafted rules encoding expert knowledge about road
%                appearance.  No training data required.
%                Theory: fuzzification → inference → defuzzification (centroid).
%
%   'nn'       — Multi-Layer Perceptron (nnRoadClassifier.m)
%                6→12→8→1 network trained per-image via backpropagation.
%                Uses ground-truth labels when available, otherwise
%                pseudo-labels from the Classical V2 segmenter.
%                Theory: forward pass, cross-entropy loss, SGD+momentum.
%
%   'ga'       — Genetic Algorithm (gaOptimizeWeights.m)
%                Evolves optimal feature weights and a decision threshold.
%                Fitness = F1 score (with GT) or bimodality coefficient.
%                Theory: selection, uniform crossover, Gaussian mutation.
%
%   'ensemble' — Majority vote across all three methods.
%                roadMask = (fuzzy_mask + nn_mask + ga_mask) >= 2
%                Reduces individual method errors through diversity.
%
%   Inputs
%   ------
%     img    - H×W×3 uint8 RGB aerial image
%     gtMask - H×W logical ground-truth mask (pass [] if not available)
%     params - struct with (at minimum) the field:
%                .scMethod  'fuzzy' | 'nn' | 'ga' | 'ensemble'
%              plus any method-specific parameters forwarded transparently.
%
%   Output
%   ------
%     roadMask - H×W logical binary road mask

    % ------------------------------------------------------------------ %
    % Input guards                                                         %
    % ------------------------------------------------------------------ %
    if nargin < 2, gtMask = []; end
    if nargin < 3 || isempty(params), params = struct(); end
    if ~isfield(params, 'scMethod'), params.scMethod = 'fuzzy'; end

    method = lower(strtrim(params.scMethod));
    fprintf('   [SC] Soft-computing method: %s\n', method);

    % ------------------------------------------------------------------ %
    % Dispatch to requested method(s)                                      %
    % ------------------------------------------------------------------ %
    switch method

        case 'fuzzy'
            roadMask = fuzzyRoadSegment(img, params);

        case 'nn'
            roadMask = nnRoadClassifier(img, gtMask, params);

        case 'ga'
            roadMask = gaOptimizeWeights(img, gtMask, params);

        case 'ensemble'
            % Run all three methods and take a majority vote (≥2 agree)
            fprintf('   [SC] Running ensemble (Fuzzy + NN + GA) …\n');

            fprintf('   [SC-1/3] Fuzzy Logic …\n');
            m1 = fuzzyRoadSegment(img, params);

            fprintf('   [SC-2/3] Neural Network …\n');
            m2 = nnRoadClassifier(img, gtMask, params);

            fprintf('   [SC-3/3] Genetic Algorithm …\n');
            m3 = gaOptimizeWeights(img, gtMask, params);

            % Majority vote: pixel is road if ≥ 2 of 3 methods agree
            votes    = uint8(m1) + uint8(m2) + uint8(m3);
            roadMask = votes >= 2;

            fprintf('   [SC] Ensemble vote: Fuzzy=%d  NN=%d  GA=%d  Final=%d pixels\n', ...
                    sum(m1(:)), sum(m2(:)), sum(m3(:)), sum(roadMask(:)));

        otherwise
            error('segmentRoadMaskSC:unknownMethod', ...
                  ['Unknown scMethod "%s". ', ...
                   'Valid options: ''fuzzy'', ''nn'', ''ga'', ''ensemble''.'], method);
    end
end
