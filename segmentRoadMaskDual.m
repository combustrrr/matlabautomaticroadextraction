function [roadMask, methodResults] = segmentRoadMaskDual(img, params)
% segmentRoadMaskDual  Backward-compatible wrapper for consolidated pipeline.
%
% This project now uses a single consolidated segmentation path:
%   1) local Hugging Face model
%   2) automatic Classical V2 fallback (inside segmentRoadMaskHuggingFace)
%
% The function name is preserved only for compatibility with older scripts.

    roadMask = segmentRoadMaskHuggingFace(img, params);

    methodResults = struct();
    methodResults.selected = 'local_hf_with_classical_v2_fallback';
    methodResults.local_hf.mask = roadMask;
end

