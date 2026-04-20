function results = compareMetrics(metricsA, metricsB, alpha)
% compareMetrics  Compare two sets of per-image evaluation metrics using
%                 the Wilcoxon signed-rank test and print a formatted report.
%
%   results = compareMetrics(metricsA, metricsB)
%   results = compareMetrics(metricsA, metricsB, alpha)
%
%   Each input struct must contain equal-length column vectors for each
%   metric field. Typical usage:
%
%     metricsA.f1        = f1Scores_methodA;   % n×1 vector, one entry per image
%     metricsA.iou       = ious_methodA;
%     metricsA.precision = precisions_methodA;
%     metricsA.recall    = recalls_methodA;
%     metricsA.bf1       = bf1Scores_methodA;
%     metricsA.name      = 'Classical (Otsu+Canny)';   % optional display name
%
%     metricsB. ...      = (same fields, same image ordering)
%     metricsB.name      = 'Deep Learning (U-Net)';
%
%   The Wilcoxon signed-rank test (signrank) is used because the two sets
%   of scores are PAIRED — both methods are run on the exact same images.
%   It makes no parametric normality assumption, making it well-suited for
%   small datasets.
%
%   Inputs:
%     metricsA - struct with per-image metric vectors (and optional .name)
%     metricsB - struct with per-image metric vectors (and optional .name)
%     alpha    - significance level (default 0.05)
%
%   Output:
%     results  - struct with fields: f1, iou, precision, recall, bf1
%                Each field is a sub-struct: {p, h, median_diff}
%                  p           - two-sided p-value
%                  h           - hypothesis test result: 1 = reject the null
%                                (i.e. the two methods differ significantly at
%                                level alpha), 0 = fail to reject
%                  median_diff - median of (A − B) per image
%
%   Notes:
%     • Requires the Statistics and Machine Learning Toolbox (signrank).
%       If unavailable the function falls back to a sign test approximation
%       and prints a warning.
%     • Needs at least 6 paired observations for a valid test (signrank
%       returns p = 1 for n < 6).

    % ------------------------------------------------------------------ %
    % Input handling
    % ------------------------------------------------------------------ %
    if nargin < 3 || isempty(alpha)
        alpha = 0.05;
    end

    nameA = 'Method A';
    nameB = 'Method B';
    if isfield(metricsA, 'name'), nameA = metricsA.name; end
    if isfield(metricsB, 'name'), nameB = metricsB.name; end

    metricNames = {'precision', 'recall', 'f1', 'iou', 'bf1'};
    displayNames = {'Precision', 'Recall', 'F1-Score', 'IoU', 'BF1'};

    % Check whether signrank is available (part of octave-statistics)
    hasSignrank = exist('signrank', 'file') == 2;
    if ~hasSignrank
        warning('compareMetrics:noSignrank', ...
                ['signrank not found. ' ...
                 'Install octave-statistics and run: pkg load statistics. ' ...
                 'Falling back to sign test approximation.']);
    end

    % ------------------------------------------------------------------ %
    % Run tests
    % ------------------------------------------------------------------ %
    fprintf('\n=== STATISTICAL COMPARISON (Wilcoxon signed-rank, α=%.2f) ===\n', alpha);
    fprintf('  Method A : %s\n', nameA);
    fprintf('  Method B : %s\n', nameB);
    fprintf('  %-12s  %8s  %8s  %8s  %10s  %6s\n', ...
            'Metric', 'Mean A', 'Mean B', 'Med(A-B)', 'p-value', 'Sig?');
    fprintf('  %s\n', repmat('-', 1, 62));

    results = struct();

    for k = 1 : numel(metricNames)
        field = metricNames{k};
        dname = displayNames{k};

        if ~isfield(metricsA, field) || ~isfield(metricsB, field)
            continue;
        end

        a = metricsA.(field)(:);
        b = metricsB.(field)(:);

        if numel(a) ~= numel(b)
            warning('compareMetrics:lengthMismatch', ...
                    'Skipping %s: vectors have different lengths (%d vs %d).', ...
                    field, numel(a), numel(b));
            continue;
        end

        n = numel(a);
        diff = a - b;
        medDiff = median(diff);

        if hasSignrank && n >= 6
            [p, h] = signrank(a, b, 'alpha', alpha);
        else
            % Sign test fallback: count how often A > B
            nPos = sum(diff > 0);
            nNeg = sum(diff < 0);
            nTie = n - nPos - nNeg;
            n_eff = n - nTie;
            if n_eff == 0
                p = 1; h = 0;
            else
                % Binomial p-value (two-sided)
                p = 2 * min(binocdf(min(nPos, nNeg), n_eff, 0.5), ...
                            1 - binocdf(min(nPos, nNeg) - 1, n_eff, 0.5));
                h = double(p < alpha);
            end
        end

        sigStr = '';
        if h, sigStr = '  ***'; end

        fprintf('  %-12s  %8.4f  %8.4f  %+8.4f  %10.4f  %s\n', ...
                dname, mean(a), mean(b), medDiff, p, sigStr);

        r.p           = p;
        r.h           = h;
        r.median_diff = medDiff;
        results.(field) = r;
    end

    fprintf('\n  *** p < %.2f — difference is statistically significant\n', alpha);
    fprintf('  Positive Med(A-B) means Method A scores higher on that metric.\n\n');
end
