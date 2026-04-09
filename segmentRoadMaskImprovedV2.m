function roadMask = segmentRoadMaskImprovedV2(img, params)
% segmentRoadMaskImprovedV2  Multi-feature road segmentation using
%                            color, texture, and intensity cues.
%
%   roadMask = segmentRoadMaskImprovedV2(img)         uses default parameters
%   roadMask = segmentRoadMaskImprovedV2(img, params) uses caller-supplied parameters
%
%   Strategy - Multi-Feature Fusion:
%   Roads in aerial imagery have these distinctive characteristics:
%     1. COLOR: Low saturation (gray/neutral colors)
%     2. TEXTURE: Low local variance (smooth surfaces)
%     3. INTENSITY: Medium brightness (not too dark, not too bright)
%     4. UNIFORMITY: Low R-G-B variance (balanced RGB values)
%
%   This method computes a road likelihood score from multiple features
%   and applies adaptive thresholding for robust detection.
%
%   Inputs:
%     img    - H×W×3 RGB aerial image (uint8)
%     params - (optional) struct with parameters
%
%   Output:
%     roadMask - H×W logical binary mask (true = road)

    % ------------------------------------------------------------------ %
    % Default parameters
    % ------------------------------------------------------------------ %
    if nargin < 2 || isempty(params)
        params = struct();
    end
    if ~isfield(params, 'satWeight'),       params.satWeight       = 0.35; end
    if ~isfield(params, 'textureWeight'),   params.textureWeight   = 0.30; end
    if ~isfield(params, 'intensityWeight'), params.intensityWeight = 0.20; end
    if ~isfield(params, 'uniformityWeight'),params.uniformityWeight= 0.15; end
    if ~isfield(params, 'minArea'),         params.minArea         = 100;  end
    if ~isfield(params, 'textureRadius'),   params.textureRadius   = 5;    end

    % Convert to double for processing
    imgDouble = im2double(img);

    % ------------------------------------------------------------------ %
    % Feature 1: Saturation (from HSV) - roads have low saturation
    % ------------------------------------------------------------------ %
    hsvImg = rgb2hsv(imgDouble);
    sChannel = hsvImg(:,:,2);

    % Normalize saturation to [0,1] range where low = road-like
    % Roads typically have saturation < 0.3
    satScore = 1.0 - min(sChannel / 0.3, 1.0);

    % ------------------------------------------------------------------ %
    % Feature 2: Texture (local standard deviation) - roads are smooth
    % ------------------------------------------------------------------ %
    grayImg = rgb2gray(imgDouble);
    textureStd = stdfilt(grayImg, ones(params.textureRadius * 2 + 1));

    % CRITICAL INSIGHT: False positives have higher texture than true roads
    % TP texture: ~0.053, FP texture: ~0.087
    % Use stricter threshold to remove high-texture false positives
    textureThreshold = 0.07;  % Tuned from analysis
    textureScore = 1.0 - min(textureStd / textureThreshold, 1.0);

    % ------------------------------------------------------------------ %
    % Feature 3: Intensity - roads are medium brightness
    % ------------------------------------------------------------------ %
    % Use a Gaussian centered around mid-range intensity (0.3-0.5)
    vChannel = hsvImg(:,:,3);

    % Gaussian response for intensity (peak at 0.4)
    intensityMean = 0.4;
    intensitySigma = 0.2;
    intensityScore = exp(-(vChannel - intensityMean).^2 / (2 * intensitySigma^2));

    % ------------------------------------------------------------------ %
    % Feature 4: Color uniformity - roads have balanced RGB
    % ------------------------------------------------------------------ %
    rChannel = imgDouble(:,:,1);
    gChannel = imgDouble(:,:,2);
    bChannel = imgDouble(:,:,3);

    % Compute RGB variance per pixel
    rgbMean = (rChannel + gChannel + bChannel) / 3;
    rgbVar = ((rChannel - rgbMean).^2 + (gChannel - rgbMean).^2 + (bChannel - rgbMean).^2) / 3;

    % Low variance = road-like (roads have uniform RGB)
    uniformityScore = 1.0 - min(sqrt(rgbVar) / 0.1, 1.0);

    % ------------------------------------------------------------------ %
    % Combine all features into a road likelihood score
    % ------------------------------------------------------------------ %
    totalWeight = params.satWeight + params.textureWeight + ...
                  params.intensityWeight + params.uniformityWeight;

    roadScore = (params.satWeight * satScore + ...
                 params.textureWeight * textureScore + ...
                 params.intensityWeight * intensityScore + ...
                 params.uniformityWeight * uniformityScore) / totalWeight;

    % ------------------------------------------------------------------ %
    % Threshold the road score
    % ------------------------------------------------------------------ %
    % Use SMART ADAPTIVE thresholding:
    % - Use percentile-based threshold to maintain reasonable detection rate
    % - Roads typically cover 15-30% of aerial images
    % - Target: detect ~20-35% of pixels as road candidates

    if isfield(params, 'threshold') && ~isempty(params.threshold)
        % Use user-specified threshold
        roadMask = roadScore >= params.threshold;
    else
        % ADAPTIVE: Use percentile to target ~25% detection rate
        % This balances precision and recall
        targetPercentile = 75;  % Keep top 25% of scores
        threshold = prctile(roadScore(:), targetPercentile);
        roadMask = roadScore >= threshold;
    end

    % ------------------------------------------------------------------ %
    % Morphological cleanup
    % ------------------------------------------------------------------ %
    % Remove small objects
    roadMask = bwareaopen(roadMask, params.minArea);

    % Fill holes to make road regions solid
    roadMask = imfill(roadMask, 'holes');

    % Close small gaps in road network
    try
        se = strel('disk', 3);
    catch
        % Octave fallback
        se = strel('square', 7);
    end
    roadMask = imclose(roadMask, se);

    % Remove small objects again after closing
    roadMask = bwareaopen(roadMask, params.minArea);

    % ------------------------------------------------------------------ %
    % CRITICAL: Remove high-texture false positives
    % ------------------------------------------------------------------ %
    % Analysis shows FP have texture std > 0.07 while TP have < 0.06
    % Remove regions with high average texture
    [L, numRegions] = bwlabel(roadMask);

    if numRegions > 0
        roadMaskClean = false(size(roadMask));

        for i = 1:numRegions
            region = (L == i);
            regionTexture = mean(textureStd(region));

            % Keep region if it has low enough texture
            if regionTexture < 0.08
                roadMaskClean(region) = true;
            end
        end

        roadMask = roadMaskClean;
    end
end
