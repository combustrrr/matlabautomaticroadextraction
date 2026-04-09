function edges = detectRoadEdges(mask, params)
% detectRoadEdges  Extract a 1-pixel-wide road boundary map from a binary
%                  road-area mask.
%
%   edges = detectRoadEdges(mask)         uses default parameters
%   edges = detectRoadEdges(mask, params) uses caller-supplied parameters
%
%   Strategy
%   --------
%   The Canny edge detector is applied to the smoothed boundary of the
%   road mask.  Using the logical mask (rather than the raw grayscale
%   image) ensures that edges are only generated at the perimeter of
%   segmented road regions and are not influenced by texture inside the
%   road surface or background.
%
%   Steps:
%     1. Convert the logical mask to double and apply mild Gaussian blur
%        to soften hard mask boundaries before Canny.
%     2. Run the Canny edge detector with configurable thresholds.
%     3. Skeletonise the resulting edge map to guarantee 1-pixel width.
%
%   Inputs:
%     mask   - H×W logical binary road mask (output of segmentRoadMask)
%     params - (optional) struct with any subset of the fields:
%                .sigma      Canny Gaussian sigma       (default 1.0)
%                .lowThresh  Canny low  threshold [0,1] (default 0.05)
%                .highThresh Canny high threshold [0,1] (default 0.15)
%
%   Output:
%     edges  - H×W logical binary edge image (true = road boundary pixel)

    % ------------------------------------------------------------------ %
    % Default parameters
    % ------------------------------------------------------------------ %
    if nargin < 2 || isempty(params)
        params = struct();
    end
    if ~isfield(params, 'sigma'),       params.sigma      = 1.0;  end
    if ~isfield(params, 'lowThresh'),   params.lowThresh  = 0.05; end
    if ~isfield(params, 'highThresh'),  params.highThresh = 0.15; end

    % ------------------------------------------------------------------ %
    % Step 1 – Smooth the mask boundary
    % ------------------------------------------------------------------ %
    if exist('imgaussfilt', 'file')
        smoothed = imgaussfilt(double(mask), params.sigma);
    else
        % Octave fallback: Create Gaussian kernel and apply filtering
        kernelSize = 2 * ceil(3 * params.sigma) + 1;
        [x, y] = meshgrid(-kernelSize:kernelSize, -kernelSize:kernelSize);
        kernel = exp(-(x.^2 + y.^2) / (2 * params.sigma^2));
        kernel = kernel / sum(kernel(:));
        smoothed = imfilter(double(mask), kernel, 'replicate');
    end

    % ------------------------------------------------------------------ %
    % Step 2 – Canny edge detection
    % ------------------------------------------------------------------ %
    edgeMap = edge(smoothed, 'Canny', ...
                   [params.lowThresh, params.highThresh], ...
                   params.sigma);

    % ------------------------------------------------------------------ %
    % Step 3 – Skeletonise to enforce 1-pixel width
    % ------------------------------------------------------------------ %
    edges = bwmorph(edgeMap, 'thin', Inf);
end
