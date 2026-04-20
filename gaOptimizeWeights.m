function [roadMask, bestChrom, fitnessHistory] = gaOptimizeWeights(img, gtMask, params)
% gaOptimizeWeights  Genetic Algorithm optimisation of road-segmentation
%                    feature weights and classification threshold.
%
%   [roadMask, bestChrom, fitnessHistory] = gaOptimizeWeights(img)
%   [roadMask, bestChrom, fitnessHistory] = gaOptimizeWeights(img, gtMask)
%   [roadMask, bestChrom, fitnessHistory] = gaOptimizeWeights(img, gtMask, params)
%
%   =========================================================================
%   SOFT COMPUTING THEORY — GENETIC ALGORITHMS
%   =========================================================================
%   A Genetic Algorithm (GA) is an evolutionary optimisation technique
%   inspired by the biological principles of natural selection and genetics.
%   It searches a parameter space without requiring gradient information
%   (gradient-free / black-box optimisation).
%
%   KEY COMPONENTS
%   ---------------
%   1. CHROMOSOME REPRESENTATION
%      Each individual encodes 7 real-valued genes:
%        [ w1  w2  w3  w4  w5  w6  threshold ]
%      where w_i ∈ [0,1] are feature weights (normalised to sum=1 during
%      evaluation) and threshold ∈ [0.2, 0.8] is the decision boundary.
%
%      Feature index mapping:
%        w1 = saturation    w2 = texture      w3 = intensity
%        w4 = uniformity    w5 = LBP          w6 = gradient
%
%   2. POPULATION
%      A set of popSize chromosomes, initialised by Latin Hypercube
%      sampling (approximated by uniform random here).
%
%   3. FITNESS FUNCTION
%      If ground-truth is available (supervised):
%        fitness = F1 score  =  2TP / (2TP + FP + FN)
%      evaluated on a downsampled version of the image for speed.
%      Without GT (unsupervised), the Bimodality Coefficient (BC) of the
%      road score distribution is used:
%        BC = (γ² + 1) / (κ + 3(n-1)²/(n-2)(n-3))
%      A bimodal distribution (two peaks: road vs background) has BC ≥ 0.555.
%
%   4. SELECTION — Tournament Selection
%      k individuals are drawn at random; the fittest wins.
%      Tournament size k = 3 provides selection pressure without premature
%      convergence.
%
%   5. CROSSOVER — Uniform Crossover
%      For each gene position, the offspring inherits from Parent 1 or
%      Parent 2 with equal probability (p=0.5 per gene):
%        child[i] = p1[i] if rand < 0.5 else p2[i]
%      Applied with probability p_cross = 0.80.
%
%   6. MUTATION — Gaussian Perturbation
%      Each gene is mutated independently with probability p_mut = 0.15:
%        gene ← gene + N(0, σ²)   where σ = 0.05
%      Mutated values are clamped to [0, 1] (or [0.2, 0.8] for threshold).
%
%   7. ELITISM
%      The top 2 individuals (elites) are copied unchanged to the next
%      generation, guaranteeing monotone improvement of the best fitness.
%
%   REFERENCES
%   ----------
%   Holland, J.H. (1975). Adaptation in Natural and Artificial Systems.
%   Goldberg, D.E. (1989). Genetic Algorithms in Search, Optimization,
%   and Machine Learning. Addison-Wesley.
%
%   Inputs
%   ------
%     img    - H×W×3 uint8 RGB aerial image
%     gtMask - H×W logical ground-truth road mask (or [] for unsupervised)
%     params - (optional) struct with fields:
%                .popSize    population size          (default 20)
%                .nGens      number of generations    (default 30)
%                .pCross     crossover probability    (default 0.80)
%                .pMut       per-gene mutation prob   (default 0.15)
%                .mutSigma   Gaussian mutation std    (default 0.05)
%                .eliteK     elitism count            (default 2)
%                .minArea    morphological cleanup    (default 150)
%                .closeRadius morphological closing  (default 2)
%
%   Outputs
%   -------
%     roadMask      - H×W logical road mask using optimal parameters
%     bestChrom     - 1×7 optimal chromosome [w1..w6, threshold]
%     fitnessHistory - nGens×1 best fitness per generation

    % ------------------------------------------------------------------ %
    % Default parameters                                                   %
    % ------------------------------------------------------------------ %
    if nargin < 2, gtMask = []; end
    if nargin < 3 || isempty(params), params = struct(); end
    if ~isfield(params, 'popSize'),    params.popSize    = 40;   end
    if ~isfield(params, 'nGens'),      params.nGens      = 50;   end
    if ~isfield(params, 'pCross'),     params.pCross     = 0.85; end
    if ~isfield(params, 'pMut'),       params.pMut       = 0.20; end
    if ~isfield(params, 'mutSigma'),   params.mutSigma   = 0.10; end
    if ~isfield(params, 'eliteK'),     params.eliteK     = 4;    end
    if ~isfield(params, 'minArea'),    params.minArea    = 150;  end
    if ~isfield(params, 'closeRadius'),params.closeRadius = 2;   end

    hasGT  = ~isempty(gtMask) && any(gtMask(:));
    fitMode = 'bimodality';
    if hasGT, fitMode = 'F1'; end
    fprintf('   [GA] Fitness mode: %s\n', fitMode);

    % ------------------------------------------------------------------ %
    % Feature extraction — full resolution for final mask,                %
    % downsampled (≤64×64) for fitness evaluation inside the GA loop.    %
    % ------------------------------------------------------------------ %
    fprintf('   [GA] Extracting road features (full resolution) …\n');
    feats = extractRoadFeatures(img, params);
    H = feats.H;  W = feats.W;

    % Downsampled versions for fast fitness evaluation
    maxFitDim = 64;
    scaleF    = min(1, maxFitDim / max(H, W));
    if scaleF < 1
        imgSmall = imresize(img, scaleF);
        featsSmall = extractRoadFeatures(imgSmall, params);
        if hasGT
            gtSmall = imresize(uint8(gtMask)*255, scaleF) > 127;
        else
            gtSmall = [];
        end
    else
        featsSmall = feats;
        gtSmall    = gtMask;
    end
    Xsmall = featsSmall.mat;   % (Hs*Ws) × 6

    % ------------------------------------------------------------------ %
    % STEP 1 – POPULATION INITIALISATION                                  %
    % Chromosome: [w1 w2 w3 w4 w5 w6 threshold]  (7 genes per individual)%
    % Weights are initialised uniformly in [0,1]; threshold in [0.2,0.8]. %
    % ------------------------------------------------------------------ %
    nGenes = 7;
    pop    = rand(params.popSize, nGenes);
    % Clamp threshold to [0.2, 0.8]
    pop(:, 7) = 0.2 + rand(params.popSize, 1) * 0.6;

    fitnessHistory = zeros(params.nGens, 1);
    bestFitness    = -Inf;
    bestChrom      = pop(1, :);

    fprintf('   [GA] Evolving population (%d individuals, %d generations) …\n', ...
            params.popSize, params.nGens);

    % ------------------------------------------------------------------ %
    % MAIN EVOLUTIONARY LOOP                                              %
    % ------------------------------------------------------------------ %
    for gen = 1 : params.nGens

        % ── EVALUATE FITNESS ──────────────────────────────────────────── %
        fitness = zeros(params.popSize, 1);
        for ind = 1 : params.popSize
            fitness(ind) = evaluateFitness(pop(ind,:), Xsmall, ...
                                           featsSmall.H, featsSmall.W, ...
                                           gtSmall, fitMode);
        end

        % Track best
        [genBest, iBest] = max(fitness);
        if genBest > bestFitness
            bestFitness = genBest;
            bestChrom   = pop(iBest, :);
        end
        fitnessHistory(gen) = bestFitness;

        if mod(gen, 5) == 0 || gen == 1
            fprintf('   [GA] Gen %2d/%d  best fitness=%.4f\n', ...
                    gen, params.nGens, bestFitness);
        end

        % ── ELITISM — copy top eliteK unchanged ─────────────────────── %
        [~, sortIdx] = sort(fitness, 'descend');
        elites       = pop(sortIdx(1:params.eliteK), :);

        % ── SELECTION + CROSSOVER + MUTATION → new population ───────── %
        newPop = zeros(params.popSize, nGenes);
        newPop(1:params.eliteK, :) = elites;   % elite slots

        for k = params.eliteK+1 : params.popSize

            % Tournament selection for two parents
            p1 = tournamentSelect(pop, fitness, 3);
            p2 = tournamentSelect(pop, fitness, 3);

            % Uniform crossover
            if rand < params.pCross
                mask = rand(1, nGenes) < 0.5;
                child = p1 .* mask + p2 .* (1 - mask);
            else
                child = p1;
            end

            % Gaussian mutation (per-gene, probability pMut)
            for g = 1 : nGenes
                if rand < params.pMut
                    child(g) = child(g) + randn * params.mutSigma;
                end
            end

            % Clamp gene values
            child(1:6) = max(0, min(1, child(1:6)));   % weights in [0,1]
            child(7)   = max(0.2, min(0.8, child(7))); % threshold in [0.2,0.8]

            newPop(k, :) = child;
        end

        pop = newPop;
    end

    fprintf('   [GA] Optimisation complete.  Best fitness=%.4f\n', bestFitness);
    fprintf('   [GA] Optimal weights: sat=%.3f tex=%.3f int=%.3f uni=%.3f lbp=%.3f grad=%.3f  thr=%.3f\n', ...
            bestChrom(1), bestChrom(2), bestChrom(3), ...
            bestChrom(4), bestChrom(5), bestChrom(6), bestChrom(7));

    % ------------------------------------------------------------------ %
    % APPLY BEST CHROMOSOME AT FULL RESOLUTION                           %
    % ------------------------------------------------------------------ %
    roadScore = computeWeightedScore(bestChrom(1:6), feats.mat, H, W);
    roadMask  = roadScore >= bestChrom(7);

    % Morphological cleanup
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

    fprintf('   [GA] Segmentation complete: %d road pixels (%.1f%%)\n', ...
            sum(roadMask(:)), 100*sum(roadMask(:))/numel(roadMask));
end


% =========================================================================
% Local helpers
% =========================================================================

function score = computeWeightedScore(weights, X, H, W)
% Compute normalised weighted sum of 6 features → H×W road score map.
    w = weights(:)';                      % 1×6
    w = max(w, 0);                        % non-negative
    w = w / (sum(w) + eps);               % normalise to sum=1
    scoreVec = X * w';                    % (H*W)×1
    score    = reshape(scoreVec, H, W);
end

function fit = evaluateFitness(chrom, X, H, W, gtMask, fitMode)
% Evaluate a single chromosome on the (downsampled) feature matrix.
    score    = computeWeightedScore(chrom(1:6), X, H, W);
    roadMask = score >= chrom(7);

    if strcmp(fitMode, 'F1') && ~isempty(gtMask)
        % Supervised fitness: F1 score
        TP = sum(sum(roadMask &  gtMask));
        FP = sum(sum(roadMask & ~gtMask));
        FN = sum(sum(~roadMask & gtMask));
        fit = 2*TP / (2*TP + FP + FN + eps);
    else
        % Unsupervised fitness: Pearson's Bimodality Coefficient (BC)
        % Reference: DeCarlo, L.T. (1997). On the meaning and use of kurtosis.
        %            Psychological Methods, 2(3), 292-307.
        %
        % Formula: BC = (γ² + 1) / (κ + correction)
        %   γ = skewness,  κ = excess kurtosis
        %   correction = 3(n−1)² / [(n−2)(n−3)]   (finite-sample adjustment)
        % A bimodal distribution has BC ≥ 0.555 (uniform = 5/9 ≈ 0.555).
        sv = score(:);
        n  = numel(sv);
        if n < 4
            fit = 0; return;
        end
        mu = mean(sv);
        sigma = std(sv) + eps;
        gamma = mean(((sv - mu)/sigma).^3);  % skewness
        kappa = mean(((sv - mu)/sigma).^4);  % kurtosis
        % Pearson's BC  (target: BC > 0.555 for bimodal)
        correction = 3 * (n-1)^2 / ((n-2)*(n-3) + eps);
        BC = (gamma^2 + 1) / (kappa + correction + eps);
        fit = min(BC / 0.8, 1);  % normalise so ~1 = well separated
    end
end

function winner = tournamentSelect(pop, fitness, k)
% Tournament selection: pick k random individuals, return the fittest.
    popSize = size(pop, 1);
    idx     = randperm(popSize, min(k, popSize));
    [~, best] = max(fitness(idx));
    winner    = pop(idx(best), :);
end
