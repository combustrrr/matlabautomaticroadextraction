function [roadMask, fuzzyScore] = fuzzyRoadSegment(img, params)
% fuzzyRoadSegment  Mamdani Fuzzy Inference System for road segmentation.
%
%   [roadMask, fuzzyScore] = fuzzyRoadSegment(img)
%   [roadMask, fuzzyScore] = fuzzyRoadSegment(img, params)
%
%   =========================================================================
%   SOFT COMPUTING THEORY — FUZZY LOGIC
%   =========================================================================
%   A fuzzy inference system (FIS) generalises classical Boolean logic by
%   allowing partial membership.  Instead of asking "is this pixel a road?
%   (yes/no)", we ask "to what degree is this pixel road-like?" using
%   membership functions μ: ℝ → [0, 1].
%
%   This implementation follows the Mamdani FIS architecture:
%
%   1. FUZZIFICATION
%      Each of the six input features is mapped through three fuzzy sets:
%        LOW    — trapmf(x; 0, 0, a, b)   — feature is low / road-unlikely
%        MEDIUM — trimf(x; a, b, c)       — intermediate value
%        HIGH   — trapmf(x; b, c, 1, 1)  — feature is high / road-likely
%
%   2. FUZZY RULE BASE (9 rules)
%      Rules encode expert knowledge: roads are grey (high satScore),
%      smooth (high textureScore and lbpScore), and mid-brightness.
%      Each rule fires to degree α = MIN(μ_A, μ_B, …)  (Mamdani AND).
%
%   3. IMPLICATION
%      Each fired rule clips its output fuzzy set at firing strength α.
%
%   4. AGGREGATION
%      Rule outputs are combined with MAX (union).
%
%   5. DEFUZZIFICATION — Centroid method
%      The crisp road score is the centre of gravity of the aggregated
%      output membership function:
%
%         score = Σ_y  y · μ_agg(y) / Σ_y  μ_agg(y)
%
%      where y ranges over a discrete universe U = [0, 1] (101 points).
%
%   REFERENCES
%   ----------
%   Mamdani, E.H. & Assilian, S. (1975). An experiment in linguistic
%   synthesis with a fuzzy logic controller. Int. J. Man-Machine Studies.
%
%   Inputs
%   ------
%     img    - H×W×3 uint8 RGB aerial image
%     params - (optional) struct with fields:
%                .minArea      min road region area in px (default 150)
%                .closeRadius  morphological closing radius (default 2)
%
%   Outputs
%   -------
%     roadMask   - H×W logical binary road mask
%     fuzzyScore - H×W double crisp road likelihood in [0, 1]

    % ------------------------------------------------------------------ %
    % Default parameters                                                   %
    % ------------------------------------------------------------------ %
    if nargin < 2 || isempty(params), params = struct(); end
    if ~isfield(params, 'minArea'),    params.minArea    = 150; end
    if ~isfield(params, 'closeRadius'),params.closeRadius = 2;  end
    % Percentile of the fuzzy score used as the binary threshold.
    % Lower values detect more road pixels (higher recall, lower precision).
    if ~isfield(params, 'fuzzyThreshPct'), params.fuzzyThreshPct = 65; end

    fprintf('   [Fuzzy] Extracting road features …\n');
    feats = extractRoadFeatures(img, params);
    H = feats.H;  W = feats.W;

    % =========================================================================
    % STEP 1 – FUZZIFICATION
    % Compute membership degrees for each feature in its three fuzzy sets.
    % Membership functions (implemented below):
    %   trimf  – triangular   μ(x; a,b,c) = max(0, min((x-a)/(b-a), (c-x)/(c-b)))
    %   trapmf – trapezoidal  μ(x; a,b,c,d)
    % =========================================================================
    fprintf('   [Fuzzy] Fuzzifying 6 feature maps …\n');

    % Saturation score: [a=0.3, b=0.5 for LOW/MEDIUM boundary]
    sat_LOW  = trapmf(feats.satScore, 0.00, 0.00, 0.30, 0.50);
    sat_MED  = trimf( feats.satScore, 0.30, 0.50, 0.70);
    sat_HIGH = trapmf(feats.satScore, 0.50, 0.70, 1.00, 1.00);

    % Texture score
    tex_LOW  = trapmf(feats.textureScore, 0.00, 0.00, 0.30, 0.50);
    tex_MED  = trimf( feats.textureScore, 0.30, 0.50, 0.70);
    tex_HIGH = trapmf(feats.textureScore, 0.50, 0.70, 1.00, 1.00);

    % Intensity score
    int_LOW  = trapmf(feats.intensityScore, 0.00, 0.00, 0.30, 0.50);
    int_MED  = trimf( feats.intensityScore, 0.30, 0.50, 0.70);
    int_HIGH = trapmf(feats.intensityScore, 0.50, 0.70, 1.00, 1.00);

    % LBP score
    lbp_LOW  = trapmf(feats.lbpScore, 0.00, 0.00, 0.30, 0.50);
    lbp_HIGH = trapmf(feats.lbpScore, 0.50, 0.70, 1.00, 1.00);

    % Gradient score
    grad_HIGH = trapmf(feats.gradScore, 0.50, 0.70, 1.00, 1.00);

    % Uniformity score
    uni_HIGH = trapmf(feats.uniformityScore, 0.50, 0.70, 1.00, 1.00);

    % =========================================================================
    % STEP 2 – RULE BASE AND FIRING STRENGTHS
    %
    % 9 expert rules encoding road knowledge.
    % AND operator = min(μ_A, μ_B)   (Mamdani conjunction)
    % Each rule produces a firing strength α_k ∈ [0,1] per pixel.
    %
    %  #  | Antecedent                                   | Consequent
    %  ---|----------------------------------------------|-------------
    %  R1 | sat HIGH  AND tex HIGH                       | road HIGH   (0.95)
    %  R2 | sat HIGH  AND tex HIGH AND lbp HIGH          | road HIGH   (1.00)
    %  R3 | sat HIGH  AND tex MED                        | road MEDIUM (0.70)
    %  R4 | sat MED   AND tex HIGH                       | road MEDIUM (0.70)
    %  R5 | sat HIGH  AND int MED                        | road MEDIUM (0.60)
    %  R6 | lbp HIGH  AND tex HIGH  AND grad HIGH        | road HIGH   (0.85)
    %  R7 | uni HIGH  AND sat HIGH                       | road MEDIUM (0.65)
    %  R8 | sat LOW   OR  tex LOW                        | road LOW    (0.90)
    %  R9 | sat HIGH  AND lbp HIGH  AND int HIGH         | road HIGH   (0.80)
    % =========================================================================
    fprintf('   [Fuzzy] Evaluating 9 fuzzy rules …\n');

    % AND = element-wise min, OR = element-wise max
    alpha1 = min(sat_HIGH, tex_HIGH) * 0.95;
    alpha2 = min(min(sat_HIGH, tex_HIGH), lbp_HIGH) * 1.00;
    alpha3 = min(sat_HIGH, tex_MED) * 0.70;
    alpha4 = min(sat_MED,  tex_HIGH) * 0.70;
    alpha5 = min(sat_HIGH, int_MED)  * 0.60;
    alpha6 = min(min(lbp_HIGH, tex_HIGH), grad_HIGH) * 0.85;
    alpha7 = min(uni_HIGH, sat_HIGH) * 0.65;
    alpha8 = max(sat_LOW, tex_LOW)   * 0.90;   % fires for NON-road
    alpha9 = min(min(sat_HIGH, lbp_HIGH), int_HIGH) * 0.80;

    % =========================================================================
    % STEP 3 – IMPLICATION + AGGREGATION + DEFUZZIFICATION
    %
    % Output universe U = linspace(0, 1, 101).
    % Output fuzzy sets (Mamdani-style):
    %   road LOW:    trapmf(y; 0, 0, 0.25, 0.45)
    %   road MEDIUM: trimf( y; 0.30, 0.50, 0.70)
    %   road HIGH:   trapmf(y; 0.55, 0.75, 1, 1)
    %
    % For each pixel we compute the centroid of the aggregated MF over U.
    % =========================================================================
    fprintf('   [Fuzzy] Defuzzifying (centroid method) …\n');

    U  = linspace(0, 1, 101);   % output universe (101 points)
    dU = U(2) - U(1);           % step size for numerical integration

    % Pre-compute output membership functions over U
    out_LOW  = trapmf(U, 0.00, 0.00, 0.25, 0.45);
    out_MED  = trimf( U, 0.30, 0.50, 0.70);
    out_HIGH = trapmf(U, 0.55, 0.75, 1.00, 1.00);

    % Aggregate all HIGH-consequent rules → combined HIGH firing
    % (use max across rules that conclude "road HIGH")
    alphaHigh = max(max(max(alpha1, alpha2), alpha6), alpha9);

    % "road MEDIUM" rules
    alphaMed  = max(max(max(alpha3, alpha4), alpha5), alpha7);

    % "road LOW" — the non-road rule
    alphaLow  = alpha8;

    % Build aggregated MF at each point of U:
    %   μ_agg(y) = max( min(αHigh, out_HIGH(y)),
    %                   min(αMed,  out_MED(y)),
    %                   min(αLow,  out_LOW(y)) )
    %
    % Vectorised over pixels using broadcasting.
    % alphaXxx are H×W; out_XXX are 1×101.  Result is (H*W)×101.
    nU = numel(U);
    nP = H * W;

    aH = alphaHigh(:);   % nP×1
    aM = alphaMed(:);    % nP×1
    aL = alphaLow(:);    % nP×1

    % Clipped MFs: (nP × nU)  = min(alpha, out_MF)  broadcast
    mfH = min(repmat(aH, 1, nU), repmat(out_HIGH, nP, 1));
    mfM = min(repmat(aM, 1, nU), repmat(out_MED,  nP, 1));
    mfL = min(repmat(aL, 1, nU), repmat(out_LOW,  nP, 1));

    muAgg = max(max(mfH, mfM), mfL);   % aggregation (MAX)

    % Centroid defuzzification:
    %   score = Σ_y (y · μ_agg(y)) / Σ_y μ_agg(y)
    numerator   = muAgg * U(:);            % nP × 1
    denominator = sum(muAgg, 2);           % nP × 1
    score       = numerator ./ (denominator + eps);

    fuzzyScore = reshape(score, H, W);

    % =========================================================================
    % STEP 4 – THRESHOLD AND MORPHOLOGICAL CLEANUP
    % =========================================================================

    % Adaptive threshold: use a configurable percentile of the fuzzy score.
    % Default 65th percentile labels the top 35% of pixels as road.
    thr = prctile(fuzzyScore(:), params.fuzzyThreshPct);
    roadMask = fuzzyScore >= thr;

    roadMask = bwareaopen(roadMask, params.minArea);
    roadMask = imfill(roadMask, 'holes');
    if params.closeRadius > 0
        try
            se = strel('disk', params.closeRadius);
        catch
            se = strel('square', params.closeRadius * 2 + 1);
        end
        roadMask = imclose(roadMask, se);
    end
    roadMask = bwareaopen(roadMask, params.minArea);

    fprintf('   [Fuzzy] Segmentation complete: %d road pixels (%.1f%%)\n', ...
            sum(roadMask(:)), 100*sum(roadMask(:))/numel(roadMask));
end


% =========================================================================
% Local helpers — fuzzy membership functions
% =========================================================================

function mu = trimf(x, a, b, c)
% trimf  Triangular membership function.
%   μ(x) = max(0, min( (x−a)/(b−a) , (c−x)/(c−b) ))
    mu = max(0, min((x - a) / (b - a + eps), (c - x) / (c - b + eps)));
end

function mu = trapmf(x, a, b, c, d)
% trapmf  Trapezoidal membership function.
%   μ(x) = max(0, min( (x−a)/(b−a) , 1 , (d−x)/(d−c) ))
    left  = (x - a) / (b - a + eps);
    right = (d - x) / (d - c + eps);
    mu    = max(0, min(min(left, right), 1));
end
