function feats = extractRoadFeatures(img, params)
% extractRoadFeatures  Compute six normalised road-likelihood feature maps
%                      from an aerial/satellite RGB image.
%
%   feats = extractRoadFeatures(img)
%   feats = extractRoadFeatures(img, params)
%
%   This function centralises the feature-extraction pipeline that is
%   shared by all three soft-computing segmentation methods:
%     • Fuzzy Logic      (fuzzyRoadSegment.m)
%     • Neural Network   (nnRoadClassifier.m)
%     • Genetic Algorithm (gaOptimizeWeights.m)
%
%   FEATURE DESIGN RATIONALE
%   -------------------------
%   Roads in aerial imagery exhibit specific spectral and textural
%   properties that distinguish them from vegetation, buildings, and water.
%   Six complementary features capture these properties:
%
%   Index | Name         | Road cue                        | Formula
%   ------|--------------|----------------------------------|------------------
%     F1  | satScore     | Grey/desaturated asphalt         | 1 − min(S/0.3, 1)
%     F2  | textureScore | Smooth road surface              | 1 − min(σ_loc/θ, 1)
%     F3  | intensityScore | Mid-range brightness (~0.4)    | exp(−(V−0.4)²/0.08)
%     F4  | uniformityScore | Balanced R=G=B channels      | 1 − min(√varRGB/0.1, 1)
%     F5  | lbpScore     | Uniform micro-texture (low LBP)  | 1 − min(LBPVar/0.15, 1)
%     F6  | gradScore    | Few internal edges               | 1 − min(‖∇I‖_loc/0.08, 1)
%
%   All maps are normalised to [0, 1] where 1 = "maximally road-like".
%
%   Inputs
%   ------
%     img    - H×W×3 uint8 RGB aerial image
%     params - (optional) struct with optional fields:
%                .textureRadius  Radius for local std-dev window (default 5)
%
%   Output
%   ------
%     feats.satScore        H×W double in [0,1]
%     feats.textureScore    H×W double in [0,1]
%     feats.intensityScore  H×W double in [0,1]
%     feats.uniformityScore H×W double in [0,1]
%     feats.lbpScore        H×W double in [0,1]
%     feats.gradScore       H×W double in [0,1]
%     feats.mat             (H*W)×6 double  pixel feature matrix (one row/pixel)
%     feats.H               image height
%     feats.W               image width

    if nargin < 2 || isempty(params)
        params = struct();
    end
    if ~isfield(params, 'textureRadius'), params.textureRadius = 5; end

    imgDouble = im2double(img);
    [H, W, ~] = size(imgDouble);

    % ------------------------------------------------------------------ %
    % F1 – Saturation score                                               %
    % HSV saturation encodes colour purity.  Road asphalt is grey, so its %
    % saturation is close to 0.  Mapping:  satScore = 1 − min(S/0.3, 1)  %
    % ------------------------------------------------------------------ %
    hsvImg   = rgb2hsv(imgDouble);
    sChannel = hsvImg(:,:,2);
    satScore = 1.0 - min(sChannel / 0.3, 1.0);

    % ------------------------------------------------------------------ %
    % F2 – Texture score (local standard deviation)                       %
    % Roads have smooth surfaces: the local pixel-intensity standard       %
    % deviation is low.  An adaptive threshold θ = 0.8 × median(σ_local) %
    % scales the map to the scene's overall texture level.                %
    % ------------------------------------------------------------------ %
    % Named constants for readability and easy tuning:
    TEX_ADAPT_FACTOR = 0.8;    % how far below the median is "road-smooth"
    TEX_MIN_THRESH   = 0.05;   % absolute minimum texture threshold
    TEX_MAX_THRESH   = 0.08;   % absolute maximum texture threshold
    grayImg     = rgb2gray(imgDouble);
    winSide     = params.textureRadius * 2 + 1;
    textureStd  = stdfilt(grayImg, ones(winSide));
    medTex      = median(textureStd(:));
    texThresh   = max(TEX_MIN_THRESH, min(TEX_MAX_THRESH, medTex * TEX_ADAPT_FACTOR));
    textureScore = 1.0 - min(textureStd / texThresh, 1.0);

    % ------------------------------------------------------------------ %
    % F3 – Intensity score                                                 %
    % Road surfaces typically have mid-range brightness (V ≈ 0.4).        %
    % A Gaussian bell centred at 0.4 (σ=0.2) gives peak response there:  %
    %   intensityScore = exp(−(V − 0.4)² / (2 × 0.2²))                   %
    % ------------------------------------------------------------------ %
    vChannel      = hsvImg(:,:,3);
    intensityScore = exp(-(vChannel - 0.4).^2 / (2 * 0.2^2));

    % ------------------------------------------------------------------ %
    % F4 – Colour uniformity score                                         %
    % Road pixels have near-equal R, G, B channels (grey = R≈G≈B).        %
    % The per-pixel inter-channel variance quantifies colour imbalance:    %
    %   varRGB = ((R−μ)² + (G−μ)² + (B−μ)²) / 3 ,  μ = (R+G+B)/3       %
    %   uniformityScore = 1 − min(√varRGB / 0.1, 1)                      %
    % ------------------------------------------------------------------ %
    rCh   = imgDouble(:,:,1);
    gCh   = imgDouble(:,:,2);
    bCh   = imgDouble(:,:,3);
    rgbMu = (rCh + gCh + bCh) / 3;
    rgbVar = ((rCh-rgbMu).^2 + (gCh-rgbMu).^2 + (bCh-rgbMu).^2) / 3;
    uniformityScore = 1.0 - min(sqrt(rgbVar) / 0.1, 1.0);

    % ------------------------------------------------------------------ %
    % F5 – Local Binary Pattern variance score                             %
    % LBP encodes local texture at the micro level.  On a road the         %
    % texture pattern is highly repetitive, producing low LBP variance.   %
    % lbpScore = 1 − min(LBPVar / 0.15, 1)                               %
    % ------------------------------------------------------------------ %
    lbpVar   = computeLBPVariance(grayImg, 1);
    lbpScore = 1.0 - min(lbpVar / 0.15, 1.0);

    % ------------------------------------------------------------------ %
    % F6 – Gradient magnitude score                                        %
    % Road surfaces are homogeneous: the local Sobel gradient is low.     %
    % ∇I = √(Gx² + Gy²),  smoothed with a 11×11 mean filter.             %
    % gradScore = 1 − min(‖∇I‖_smoothed / 0.08, 1)                       %
    % ------------------------------------------------------------------ %
    sobelX  = [-1 0 1; -2 0 2; -1 0 1];
    sobelY  = sobelX';
    gradX   = imfilter(grayImg, sobelX, 'replicate');
    gradY   = imfilter(grayImg, sobelY, 'replicate');
    gradMag = sqrt(gradX.^2 + gradY.^2);
    if exist('imgaussfilt', 'file')
        localGrad = imgaussfilt(gradMag, 5);
    else
        localGrad = imfilter(gradMag, ones(11)/121, 'replicate');
    end
    gradScore = 1.0 - min(localGrad / 0.08, 1.0);

    % ------------------------------------------------------------------ %
    % Assemble output struct                                                %
    % ------------------------------------------------------------------ %
    feats.satScore        = satScore;
    feats.textureScore    = textureScore;
    feats.intensityScore  = intensityScore;
    feats.uniformityScore = uniformityScore;
    feats.lbpScore        = lbpScore;
    feats.gradScore       = gradScore;
    feats.H               = H;
    feats.W               = W;

    % Build (H*W)×6 pixel feature matrix — row k = pixel k's feature vector.
    % Column order:  [sat, texture, intensity, uniformity, lbp, grad]
    feats.mat = [satScore(:), textureScore(:), intensityScore(:), ...
                 uniformityScore(:), lbpScore(:), gradScore(:)];
end


% =========================================================================
% Local helper — Local Binary Pattern variance map
% =========================================================================
function lbpVar = computeLBPVariance(grayImg, radius)
% computeLBPVariance  Compute per-pixel LBP variance in a 5×5 window.
%
%   The 8-neighbour Local Binary Pattern (LBP) code for pixel (r,c) is:
%
%     LBP(r,c) = Σ_{p=0}^{7}  s(g_p − g_c) · 2^p
%
%   where g_c is the centre pixel value, g_p is the p-th neighbour on a
%   circle of the given radius, and s(x) = 1 if x ≥ 0 else 0.
%
%   The variance of the LBP codes in a 5×5 neighbourhood reflects
%   micro-texture uniformity:  low variance → smooth/road surface.

    if nargin < 2 || isempty(radius), radius = 1; end

    [H, W] = size(grayImg);
    angles = linspace(0, 2*pi, 9);
    angles = angles(1:8);

    lbpMap = zeros(H, W);
    for p = 1:8
        dx = round(radius * cos(angles(p)));
        dy = round(-radius * sin(angles(p)));
        shifted = circshift(grayImg, [dy, dx]);
        lbpMap  = lbpMap + (shifted >= grayImg) * 2^(p-1);
    end
    lbpMap = lbpMap / 255;   % normalise to [0, 1]

    % Local variance via E[X²] − (E[X])²
    win     = ones(5) / 25;
    mu      = imfilter(lbpMap,      win, 'replicate');
    mu2     = imfilter(lbpMap.^2,   win, 'replicate');
    lbpVar  = max(0, mu2 - mu.^2);
end
