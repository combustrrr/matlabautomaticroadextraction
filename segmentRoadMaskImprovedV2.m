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
    % Default parameters - IMPROVED V3 with adaptive tuning
    % ------------------------------------------------------------------ %
    if nargin < 2 || isempty(params)
        params = struct();
    end
    
    % Feature weights - tuned for better precision/recall balance
    if ~isfield(params, 'satWeight'),       params.satWeight       = 0.28; end
    if ~isfield(params, 'textureWeight'),   params.textureWeight   = 0.38; end
    if ~isfield(params, 'intensityWeight'), params.intensityWeight = 0.18; end
    if ~isfield(params, 'uniformityWeight'),params.uniformityWeight= 0.16; end
    
    % Morphological parameters - more aggressive cleanup
    if ~isfield(params, 'minArea'),         params.minArea         = 150;  end
    if ~isfield(params, 'textureRadius'),   params.textureRadius   = 5;    end
    
    % Adaptive detection rate target
    if ~isfield(params, 'minRoadPercent'),  params.minRoadPercent  = 10;   end
    if ~isfield(params, 'maxRoadPercent'),  params.maxRoadPercent  = 35;   end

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

    % IMPROVED: Use adaptive texture threshold based on image statistics
    % Calculate median texture of the image to adapt to different scenes
    medianTexture = median(textureStd(:));
    
    % Roads are typically smoother than median - use relative threshold
    % Stricter for high-texture scenes, more lenient for smooth scenes
    textureThreshold = max(0.05, min(0.08, medianTexture * 0.8));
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
    % Feature 5: Local Binary Pattern (LBP) - micro-texture uniformity
    % ------------------------------------------------------------------ %
    % Roads have very uniform local texture. Non-road areas (vegetation,
    % buildings, water) have high local binary pattern variance.
    % This feature provides BETTER separation than stdfilt alone.
    
    lbpVariance = computeLBPVariance(grayImg, 1);  % radius=1 for fine texture
    
    % Roads have very low LBP variance (< 0.15 typically)
    lbpThreshold = 0.15;
    lbpScore = 1.0 - min(lbpVariance / lbpThreshold, 1.0);
    
    % ------------------------------------------------------------------ %
    % Feature 6: Gradient magnitude - roads have low edge density
    % ------------------------------------------------------------------ %
    % Roads are continuous smooth regions. Non-road areas have many
    % small edges (vegetation boundaries, building edges, etc.)
    
    % Sobel gradients
    sobelX = [-1 0 1; -2 0 2; -1 0 1];
    sobelY = sobelX';
    gradX = imfilter(grayImg, sobelX, 'replicate');
    gradY = imfilter(grayImg, sobelY, 'replicate');
    gradMag = sqrt(gradX.^2 + gradY.^2);
    
    % Local average gradient (roads have low local gradient variance)
    if exist('imgaussfilt', 'file')
        localGrad = imgaussfilt(gradMag, 5);
    else
        localGrad = imfilter(gradMag, ones(11)/121, 'replicate');
    end
    
    % Low gradient = road-like
    gradThreshold = 0.08;
    gradScore = 1.0 - min(localGrad / gradThreshold, 1.0);

    % ------------------------------------------------------------------ %
    % Combine all features into a road likelihood score
    % ------------------------------------------------------------------ %
    % IMPROVED V4: 6 features with tuned weights
    %   Saturation:    0.20 (lower - poor separation in some images)
    %   Texture (std): 0.20 (good but not perfect)
    %   Intensity:     0.12 (weak feature)
    %   Uniformity:    0.12 (weak feature)
    %   LBP:           0.22 (strong - better texture separation)
    %   Gradient:      0.14 (moderate - edge context)
    
    featureWeights = struct( ...
        'saturation',    0.20, ...
        'texture',       0.20, ...
        'intensity',     0.12, ...
        'uniformity',    0.12, ...
        'lbp',           0.22, ...
        'gradient',      0.14);
    
    totalWeight = featureWeights.saturation + featureWeights.texture + ...
                  featureWeights.intensity + featureWeights.uniformity + ...
                  featureWeights.lbp + featureWeights.gradient;
    
    roadScore = (featureWeights.saturation * satScore + ...
                 featureWeights.texture * textureScore + ...
                 featureWeights.intensity * intensityScore + ...
                 featureWeights.uniformity * uniformityScore + ...
                 featureWeights.lbp * lbpScore + ...
                 featureWeights.gradient * gradScore) / totalWeight;

    % ------------------------------------------------------------------ %
    % Threshold the road score
    % ------------------------------------------------------------------ %
    % IMPROVED V3: Multi-stage adaptive thresholding
    %
    % Strategy:
    %   1. Analyze score distribution
    %   2. Use percentile-based threshold targeting road coverage
    %   3. Apply gap-based refinement if needed

    if isfield(params, 'threshold') && ~isempty(params.threshold)
        % Use user-specified threshold
        roadMask = roadScore >= params.threshold;
        fprintf('   [V2] Using fixed threshold: %.3f\n', params.threshold);
    else
        % ADAPTIVE: Analyze score distribution for optimal threshold
        scoreValues = roadScore(:);
        
        % Calculate key percentiles
        p50  = prctile(scoreValues, 50);
        p75  = prctile(scoreValues, 75);
        p90  = prctile(scoreValues, 90);
        p95  = prctile(scoreValues, 95);
        
        % Score spread indicates how confident the detection is
        scoreSpread = p90 - p50;
        
        % IMPROVED V4: More aggressive recall optimization
        % Lower the percentile thresholds to detect more road pixels
        % This trades some precision for much better recall
        if scoreSpread > 0.25
            % High confidence scores - still be somewhat selective
            targetPercentile = 70;  % was 76
            fprintf('   [V2] High score spread (%.3f) - moderate threshold\n', scoreSpread);
        elseif scoreSpread > 0.15
            % Medium confidence - prioritize recall
            targetPercentile = 65;  % was 72
            fprintf('   [V2] Medium score spread (%.3f) - recall-focused\n', scoreSpread);
        else
            % Low confidence - very permissive to catch all roads
            targetPercentile = 60;  % was 68
            fprintf('   [V2] Low score spread (%.3f) - high recall mode\n', scoreSpread);
        end
        
        threshold = prctile(scoreValues, targetPercentile);
        roadMask = roadScore >= threshold;
        
        % Check if detection rate is reasonable
        roadPercent = 100 * sum(roadMask(:)) / numel(roadMask);
        fprintf('   [V2] Adaptive threshold: %.4f (P%d, %.1f%% road pixels)\n', ...
                threshold, targetPercentile, roadPercent);
        
        % If detection rate is outside target range, adjust
        if roadPercent < params.minRoadPercent
            fprintf('   [V2] Below min road%% - lowering threshold\n');
            threshold = prctile(scoreValues, 55);
            roadMask = roadScore >= threshold;
        elseif roadPercent > params.maxRoadPercent
            fprintf('   [V2] Above max road%% - raising threshold\n');
            threshold = prctile(scoreValues, 80);
            roadMask = roadScore >= threshold;
        end
    end

    % ------------------------------------------------------------------ %
    % Morphological cleanup - IMPROVED with multi-stage processing
    % ------------------------------------------------------------------ %
    
    % Stage 1: Remove very small isolated objects (likely noise)
    roadMask = bwareaopen(roadMask, params.minArea);

    % Stage 2: Fill holes to make road regions solid
    roadMask = imfill(roadMask, 'holes');

    % Stage 3: Close small gaps in road network (larger structuring element)
    try
        se = strel('disk', 4);
    catch
        % Octave fallback
        se = strel('square', 9);
    end
    roadMask = imclose(roadMask, se);

    % Stage 4: Remove small objects again after closing
    roadMask = bwareaopen(roadMask, params.minArea);
    
    % Stage 5: Remove thin elongated artifacts (non-road shapes)
    % Roads tend to be wide connected regions, not thin lines
    try
        % Remove objects with very low area-to-perimeter ratio
        [L, numRegions] = bwlabel(roadMask);
        if numRegions > 0
            roadMaskShape = false(size(roadMask));
            for i = 1:numRegions
                region = (L == i);
                area = sum(region(:));
                perimeter = sum(bwperim(region)(:));
                
                if perimeter > 0
                    % Compactness: higher = more compact (roads are moderately compact)
                    compactness = area / (perimeter^2 + eps);
                    
                    % Keep regions that are not extremely thin
                    % Thin lines have compactness < 0.01
                    if compactness > 0.008 || area > 500
                        roadMaskShape(region) = true;
                    end
                else
                    % Single pixel or empty
                    if area > params.minArea
                        roadMaskShape(region) = true;
                    end
                end
            end
            roadMask = roadMaskShape;
        end
    catch
        % If shape analysis fails, skip this step
        warning('segmentRoadMaskImprovedV2:shapeAnalysis', ...
                'Shape-based filtering skipped');
    end

    % ------------------------------------------------------------------ %
    % CRITICAL: Remove high-texture false positives - IMPROVED
    % ------------------------------------------------------------------ %
    % Analysis shows FP have texture std > 0.07 while TP have < 0.06
    % Remove regions with high average texture
    
    [L, numRegions] = bwlabel(roadMask);

    if numRegions > 0
        roadMaskClean = false(size(roadMask));
        
        % Calculate adaptive texture threshold
        globalMedianTexture = median(textureStd(:));
        textureCutoff = max(0.065, min(0.095, globalMedianTexture * 1.1));
        
        regionsKept = 0;
        regionsRemoved = 0;

        for i = 1:numRegions
            region = (L == i);
            regionTexture = mean(textureStd(region));

            % Keep region if it has low enough texture
            if regionTexture < textureCutoff
                roadMaskClean(region) = true;
                regionsKept = regionsKept + 1;
            else
                regionsRemoved = regionsRemoved + 1;
            end
        end

        roadMask = roadMaskClean;
        fprintf('   [V2] Texture cleanup: %d regions removed, %d kept\n', ...
                regionsRemoved, regionsKept);
    end
end

% ======================================================================
% Local helper – compute Local Binary Pattern variance map
% ======================================================================
function lbpVar = computeLBPVariance(grayImg, radius)
% computeLBPVariance  Compute local binary pattern variance at each pixel.
%
%   lbpVar = computeLBPVariance(grayImg, radius)
%
%   This computes the variance of LBP codes in a local neighborhood,
%   which captures micro-texture patterns. Roads have very low LBP
%   variance (uniform texture) while vegetation/buildings have high variance.
%
%   Inputs:
%     grayImg - H×W double grayscale image [0, 1]
%     radius  - neighborhood radius in pixels (default 1)
%
%   Output:
%     lbpVar  - H×W double LBP variance map [0, 1]

    if nargin < 2 || isempty(radius)
        radius = 1;
    end

    [H, W] = size(grayImg);
    
    % Get 8 neighbors at given radius
    % For radius=1: 3x3 neighborhood
    % For radius=2: 5x5 neighborhood (sampling at radius distance)
    
    % Define 8 sampling points on circle of given radius
    angles = linspace(0, 2*pi, 9);
    angles = angles(1:8);
    
    % Pre-allocate LBP image
    lbpMap = zeros(H, W);
    
    % Compute LBP code for each pixel
    for p = 1:8
        angle = angles(p);
        dx = round(radius * cos(angle));
        dy = round(-radius * sin(angle));  % negative for correct orientation
        
        % Shift image to get neighbor values
        shifted = circshift(grayImg, [dy, dx]);
        
        % Compare with center
        lbpMap = lbpMap + (shifted >= grayImg) * 2^(p-1);
    end
    
    % Normalize LBP to [0, 1]
    lbpMap = lbpMap / 255;
    
    % Compute local variance of LBP codes
    % Use a small window for local statistics
    windowSize = 5;
    lbpMean = imfilter(lbpMap, ones(windowSize)/windowSize^2, 'replicate');
    lbpVar = imfilter(lbpMap.^2, ones(windowSize)/windowSize^2, 'replicate') - lbpMean.^2;
    
    % Clamp to valid range
    lbpVar = max(0, lbpVar);
end
