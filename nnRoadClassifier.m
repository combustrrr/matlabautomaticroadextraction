function [roadMask, prob] = nnRoadClassifier(img, gtMask, params)
% nnRoadClassifier  Pixel-level road classification using a Multi-Layer
%                   Perceptron (MLP) trained from scratch via backpropagation.
%
%   [roadMask, prob] = nnRoadClassifier(img)
%   [roadMask, prob] = nnRoadClassifier(img, gtMask)
%   [roadMask, prob] = nnRoadClassifier(img, gtMask, params)
%
%   =========================================================================
%   SOFT COMPUTING THEORY — ARTIFICIAL NEURAL NETWORKS
%   =========================================================================
%   An Artificial Neural Network (ANN) is a directed graph of computational
%   units (neurons) organised in layers.  Each neuron computes:
%
%     z = W · x + b                  (linear combination)
%     a = f(z)                       (non-linear activation)
%
%   NETWORK ARCHITECTURE  (6 → 12 → 8 → 1)
%   ----------------------------------------
%     Input  layer : 6 neurons  — one per road-likelihood feature
%     Hidden layer 1: 12 neurons — tanh activation
%     Hidden layer 2: 8  neurons — tanh activation
%     Output layer : 1  neuron  — sigmoid activation → P(road | x)
%
%   ACTIVATION FUNCTIONS
%   --------------------
%     tanh(z)     = (e^z − e^{−z}) / (e^z + e^{−z})       range (−1, 1)
%     sigmoid(z)  = 1 / (1 + e^{−z})                       range (0,  1)
%
%   FORWARD PROPAGATION (layer notation: 0=input, 1=h1, 2=h2, 3=output)
%   -----------------------------------------------------------------------
%     A0 = X                     (N × 6  input feature matrix)
%     Z1 = A0 · W1' + b1         (N × 12)
%     A1 = tanh(Z1)
%     Z2 = A1 · W2' + b2         (N × 8)
%     A2 = tanh(Z2)
%     Z3 = A2 · W3' + b3         (N × 1)
%     A3 = sigmoid(Z3)           (predicted road probability per pixel)
%
%   LOSS FUNCTION — Binary Cross-Entropy
%   -------------------------------------
%     L = − (1/N) Σ [ y·log(â) + (1−y)·log(1−â) ]
%
%     where y ∈ {0,1} is the label and â = A3 is the prediction.
%
%   BACKPROPAGATION (gradient descent, chain rule)
%   -----------------------------------------------
%     dL/dZ3 = A3 − Y
%     dL/dW3 = (1/N) A2' · dZ3
%     dL/db3 = (1/N) sum(dZ3)
%     dZ2    = (dZ3 · W3) .* tanh'(Z2)   [tanh'(z) = 1 − tanh(z)²]
%     dL/dW2 = (1/N) A1' · dZ2
%     dL/db2 = (1/N) sum(dZ2)
%     dZ1    = (dZ2 · W2) .* tanh'(Z1)
%     dL/dW1 = (1/N) A0' · dZ1
%     dL/db1 = (1/N) sum(dZ1)
%
%   PARAMETER UPDATES (SGD with momentum)
%   ---------------------------------------
%     v_W = β·v_W − η·dL/dW       (momentum update)
%     W  ← W + v_W
%     (β = 0.9, η = 0.01)
%
%   TRAINING DATA
%   -------------
%   If a ground-truth mask is supplied the network is trained on a balanced
%   subsample (road / non-road 50:50, up to 8 000 pixels total).
%   If no GT is available, pseudo-labels from the Classical V2 segmenter
%   are used instead — a form of weakly supervised learning.
%
%   Inputs
%   ------
%     img    - H×W×3 uint8 RGB aerial image
%     gtMask - H×W logical ground-truth road mask (or [] for pseudo-labels)
%     params - (optional) struct with fields:
%                .nSamples   training sample count (default 8000)
%                .epochs     training epochs        (default 50)
%                .lr         learning rate          (default 0.01)
%                .momentum   SGD momentum           (default 0.9)
%                .batchSize  mini-batch size        (default 128)
%                .minArea    morphological cleanup  (default 150)
%                .closeRadius morphological closing (default 2)
%
%   Outputs
%   -------
%     roadMask - H×W logical binary road mask
%     prob     - H×W double predicted road probability in [0, 1]

    % ------------------------------------------------------------------ %
    % Default parameters                                                   %
    % ------------------------------------------------------------------ %
    if nargin < 2, gtMask = []; end
    if nargin < 3 || isempty(params), params = struct(); end
    if ~isfield(params, 'nSamples'),   params.nSamples   = 8000;  end
    if ~isfield(params, 'epochs'),     params.epochs     = 50;    end
    if ~isfield(params, 'lr'),         params.lr         = 0.01;  end
    if ~isfield(params, 'momentum'),   params.momentum   = 0.9;   end
    if ~isfield(params, 'batchSize'),  params.batchSize  = 128;   end
    if ~isfield(params, 'minArea'),    params.minArea    = 150;   end
    if ~isfield(params, 'closeRadius'),params.closeRadius = 2;    end
    % Seed for weight initialisation — set to 0 to use the current random state
    if ~isfield(params, 'nnSeed'),     params.nnSeed     = 42;    end

    % ------------------------------------------------------------------ %
    % Feature extraction                                                   %
    % ------------------------------------------------------------------ %
    fprintf('   [NN] Extracting road features …\n');
    feats = extractRoadFeatures(img, params);
    H = feats.H;  W = feats.W;
    X = feats.mat;   % (H*W) × 6  —  each row is a pixel's feature vector

    % ------------------------------------------------------------------ %
    % Obtain training labels                                               %
    % ------------------------------------------------------------------ %
    if ~isempty(gtMask) && any(gtMask(:))
        labels = gtMask(:);   % logical (H*W) × 1
        labelSource = 'ground-truth';
    else
        fprintf('   [NN] No GT mask — generating pseudo-labels from Classical V2 …\n');
        pseudoMask = segmentRoadMaskImprovedV2(img, params);
        labels = pseudoMask(:);
        labelSource = 'pseudo-labels (Classical V2)';
    end
    fprintf('   [NN] Training label source: %s\n', labelSource);

    % ------------------------------------------------------------------ %
    % Build balanced training sample                                       %
    % ------------------------------------------------------------------ %
    idxRoad    = find(labels == 1);
    idxBground = find(labels == 0);

    nHalf = min(floor(params.nSamples / 2), min(numel(idxRoad), numel(idxBground)));
    if nHalf < 50
        % Very few road pixels — relax balance
        nHalf = max(50, min(floor(params.nSamples/2), numel(idxRoad)));
        nHalf = min(nHalf, numel(idxBground));
    end

    % Random subsample (reproducible within session)
    pR = randperm(numel(idxRoad),    nHalf);
    pB = randperm(numel(idxBground), nHalf);

    idxTrain = [idxRoad(pR); idxBground(pB)];
    Xtrain   = X(idxTrain, :);         % (2*nHalf) × 6
    Ytrain   = double(labels(idxTrain));  % (2*nHalf) × 1

    % Shuffle training set
    perm   = randperm(size(Xtrain, 1));
    Xtrain = Xtrain(perm, :);
    Ytrain = Ytrain(perm, :);

    N_train = size(Xtrain, 1);
    fprintf('   [NN] Training on %d pixels (%d road, %d background) …\n', ...
            N_train, nHalf, nHalf);

    % ------------------------------------------------------------------ %
    % Network initialisation (He / Glorot-style scaled random weights)    %
    % ------------------------------------------------------------------ %
    % The seed can be set via params.nnSeed for reproducibility.
    % Set params.nnSeed = 0 to use the current global random state instead.
    if params.nnSeed ~= 0
        rng(params.nnSeed);
    end
    n0 = 6;  n1 = 12;  n2 = 8;  n3 = 1;

    % Weights: W1 (n1×n0), W2 (n2×n1), W3 (n3×n2)
    W1 = randn(n1, n0) * sqrt(2/n0);
    b1 = zeros(n1, 1);
    W2 = randn(n2, n1) * sqrt(2/n1);
    b2 = zeros(n2, 1);
    W3 = randn(n3, n2) * sqrt(2/n2);
    b3 = zeros(n3, 1);

    % Momentum velocity buffers (same shape as weights)
    vW1 = zeros(size(W1));  vb1 = zeros(size(b1));
    vW2 = zeros(size(W2));  vb2 = zeros(size(b2));
    vW3 = zeros(size(W3));  vb3 = zeros(size(b3));

    eta  = params.lr;        % learning rate
    beta = params.momentum;  % momentum coefficient
    bsz  = params.batchSize;

    % ------------------------------------------------------------------ %
    % TRAINING LOOP — mini-batch SGD with momentum                        %
    % ------------------------------------------------------------------ %
    for epoch = 1 : params.epochs

        % Shuffle each epoch
        perm   = randperm(N_train);
        Xep    = Xtrain(perm, :);
        Yep    = Ytrain(perm, :);
        epochLoss = 0;

        for bStart = 1 : bsz : N_train
            bEnd = min(bStart + bsz - 1, N_train);
            Xb   = Xep(bStart:bEnd, :);    % (b) × 6
            Yb   = Yep(bStart:bEnd, :);    % (b) × 1

            % -- FORWARD PASS ------------------------------------------ %
            Z1 = Xb * W1' + repmat(b1', size(Xb,1), 1);   % (b)×12
            A1 = tanh(Z1);

            Z2 = A1 * W2' + repmat(b2', size(A1,1), 1);   % (b)×8
            A2 = tanh(Z2);

            Z3 = A2 * W3' + repmat(b3', size(A2,1), 1);   % (b)×1
            A3 = 1 ./ (1 + exp(-Z3));                      % sigmoid

            % Binary cross-entropy loss (clipped for numerical stability)
            A3c       = max(min(A3, 1-1e-7), 1e-7);
            bLoss     = -mean(Yb .* log(A3c) + (1-Yb) .* log(1-A3c));
            epochLoss = epochLoss + bLoss;

            % -- BACKPROPAGATION --------------------------------------- %
            b  = size(Xb, 1);

            % Output layer gradient
            dZ3 = A3 - Yb;                               % (b)×1

            % Layer 3 gradients
            dW3 = (dZ3' * A2) / b;                       % (n3×n2)
            db3 = sum(dZ3, 1)' / b;                      % (n3×1)

            % Propagate through tanh layer 2: tanh'(z) = 1 − tanh²(z)
            dA2 = dZ3 * W3;                              % (b)×n2
            dZ2 = dA2 .* (1 - A2.^2);                   % element-wise

            % Layer 2 gradients
            dW2 = (dZ2' * A1) / b;                       % (n2×n1)
            db2 = sum(dZ2, 1)' / b;                      % (n2×1)

            % Propagate through tanh layer 1
            dA1 = dZ2 * W2;                              % (b)×n1
            dZ1 = dA1 .* (1 - A1.^2);

            % Layer 1 gradients
            dW1 = (dZ1' * Xb) / b;                       % (n1×n0)
            db1 = sum(dZ1, 1)' / b;                      % (n1×1)

            % -- SGD WITH MOMENTUM ------------------------------------- %
            % v = β·v − η·grad   then   W ← W + v
            vW3 = beta*vW3 - eta*dW3;  W3 = W3 + vW3;
            vb3 = beta*vb3 - eta*db3;  b3 = b3 + vb3;
            vW2 = beta*vW2 - eta*dW2;  W2 = W2 + vW2;
            vb2 = beta*vb2 - eta*db2;  b2 = b2 + vb2;
            vW1 = beta*vW1 - eta*dW1;  W1 = W1 + vW1;
            vb1 = beta*vb1 - eta*db1;  b1 = b1 + vb1;
        end

        % Print progress every 10 epochs
        nBatches = ceil(N_train / bsz);
        if mod(epoch, 10) == 0 || epoch == 1
            fprintf('   [NN] Epoch %3d/%d  loss=%.4f\n', ...
                    epoch, params.epochs, epochLoss / nBatches);
        end
    end

    % ------------------------------------------------------------------ %
    % INFERENCE — forward pass on all pixels                              %
    % ------------------------------------------------------------------ %
    fprintf('   [NN] Running inference on all %d pixels …\n', H*W);

    % Process in chunks to avoid large memory allocations
    chunkSize = 10000;
    probVec   = zeros(H*W, 1);
    for cStart = 1 : chunkSize : H*W
        cEnd = min(cStart + chunkSize - 1, H*W);
        Xc   = X(cStart:cEnd, :);

        Z1c = Xc * W1' + repmat(b1', size(Xc,1), 1);
        A1c = tanh(Z1c);
        Z2c = A1c * W2' + repmat(b2', size(A1c,1), 1);
        A2c = tanh(Z2c);
        Z3c = A2c * W3' + repmat(b3', size(A2c,1), 1);
        probVec(cStart:cEnd) = 1 ./ (1 + exp(-Z3c));
    end

    prob = reshape(probVec, H, W);

    % ------------------------------------------------------------------ %
    % Threshold and morphological cleanup                                 %
    % ------------------------------------------------------------------ %
    roadMask = prob >= 0.5;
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

    fprintf('   [NN] Segmentation complete: %d road pixels (%.1f%%)\n', ...
            sum(roadMask(:)), 100*sum(roadMask(:))/numel(roadMask));
end
