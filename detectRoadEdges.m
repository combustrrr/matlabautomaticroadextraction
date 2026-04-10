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
%     1. Pre-process mask: morphological cleanup to remove artifacts
%     2. Extract boundary using gradient-based method
%     3. Apply mild Gaussian blur to soften hard mask boundaries
%     4. Run Canny edge detector with ADAPTIVE thresholds
%     5. Post-process: remove spurious edges, skeletonise
%
%   Inputs:
%     mask   - H×W logical binary road mask (output of segmentRoadMask)
%     params - (optional) struct with any subset of the fields:
%                .sigma      Canny Gaussian sigma       (default 1.2)
%                .lowThresh  Canny low  threshold [0,1] (default 0.08)
%                .highThresh Canny high threshold [0,1] (default 0.20)
%
%   Output:
%     edges  - H×W logical binary edge image (true = road boundary pixel)

    % ------------------------------------------------------------------ %
    % Default parameters - IMPROVED for better edge quality
    % ------------------------------------------------------------------ %
    if nargin < 2 || isempty(params)
        params = struct();
    end
    if ~isfield(params, 'sigma'),       params.sigma      = 1.2;  end
    if ~isfield(params, 'lowThresh'),   params.lowThresh  = 0.08; end
    if ~isfield(params, 'highThresh'),  params.highThresh = 0.20; end

    % ------------------------------------------------------------------ %
    % Step 0 – Pre-process mask to remove artifacts before edge detection
    % ------------------------------------------------------------------ %
    % Remove tiny isolated regions that create spurious edges
    cleanMask = bwareaopen(mask, 50);
    
    % Fill small holes that create internal edges
    cleanMask = imfill(cleanMask, 'holes');

    % ------------------------------------------------------------------ %
    % Step 1 – Extract boundary mask directly
    % ------------------------------------------------------------------ %
    % Use morphological gradient for precise boundary extraction
    try
        se = strel('disk', 1);
    catch
        se = strel('square', 3);
    end
    eroded = imerode(cleanMask, se);
    boundaryMask = cleanMask & ~eroded;

    % ------------------------------------------------------------------ %
    % Step 2 – Smooth the boundary for Canny input
    % ------------------------------------------------------------------ %
    if exist('imgaussfilt', 'file')
        smoothed = imgaussfilt(double(boundaryMask), params.sigma);
    else
        % Octave fallback: Create Gaussian kernel and apply filtering
        kernelSize = 2 * ceil(3 * params.sigma) + 1;
        [x, y] = meshgrid(-kernelSize:kernelSize, -kernelSize:kernelSize);
        kernel = exp(-(x.^2 + y.^2) / (2 * params.sigma^2));
        kernel = kernel / sum(kernel(:));
        smoothed = imfilter(double(boundaryMask), kernel, 'replicate');
    end

    % ------------------------------------------------------------------ %
    % Step 3 – ADAPTIVE Canny edge detection
    % ------------------------------------------------------------------ %
    % Calculate edge statistics to adapt thresholds
    boundaryPixels = boundaryMask(:);
    totalPixels = numel(boundaryPixels);
    boundaryDensity = sum(boundaryPixels) / totalPixels;
    
    % Adaptive threshold adjustment based on boundary density
    if boundaryDensity > 0.10
        % Dense boundaries - use higher thresholds to reduce noise
        lowThresh = params.lowThresh * 1.3;
        highThresh = params.highThresh * 1.3;
    elseif boundaryDensity < 0.03
        % Sparse boundaries - use lower thresholds for sensitivity
        lowThresh = params.lowThresh * 0.7;
        highThresh = params.highThresh * 0.7;
    else
        % Normal density - use configured thresholds
        lowThresh = params.lowThresh;
        highThresh = params.highThresh;
    end
    
    % Clamp thresholds to valid range
    lowThresh = min(max(lowThresh, 0.01), 0.3);
    highThresh = min(max(highThresh, 0.05), 0.5);

    edgeMap = edge(smoothed, 'Canny', [lowThresh, highThresh], params.sigma);

    % ------------------------------------------------------------------ %
    % Step 4 – Post-process edges
    % ------------------------------------------------------------------ %
    
    % Remove tiny disconnected edge fragments
    edgeMap = bwareaopen(edgeMap, 10);
    
    % Connect nearby edge segments (bridging small gaps)
    try
        seConnect = strel('line', 3, 45);
        edgeMap = imclose(edgeMap, seConnect);
    catch
        % Skip if strel not available
    end

    % ------------------------------------------------------------------ %
    % Step 5 – Skeletonise to enforce 1-pixel width
    % ------------------------------------------------------------------ %
    edges = bwmorph(edgeMap, 'thin', Inf);
    
    % Final cleanup: remove spur pixels at endpoints
    % Apply one iteration of spur removal
    try
        edges = bwmorph(edges, 'spur', 1);
    catch
        % Skip if 'spur' not available
    end
end
