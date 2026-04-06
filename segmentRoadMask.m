function mask = segmentRoadMask(pre, params)
% segmentRoadMask  Produce a binary road-area mask from a preprocessed
%                  grayscale aerial image.
%
%   mask = segmentRoadMask(pre)         uses default parameters
%   mask = segmentRoadMask(pre, params) uses caller-supplied parameters
%
%   Strategy
%   --------
%   Roads in aerial imagery tend to appear as bright, relatively uniform
%   regions compared with vegetation and shadows.  The function uses
%   Otsu-based global thresholding refined by a morphological clean-up
%   sequence:
%     1. Global threshold (Otsu) to create an initial binary map.
%     2. Morphological opening  – remove thin speckle noise.
%     3. Morphological closing  – bridge small gaps inside road areas.
%     4. Fill isolated holes    – ensure road polygons are solid.
%     5. Remove small objects   – discard non-road fragments.
%
%   Inputs:
%     pre    - H×W uint8 preprocessed grayscale image (output of
%              preprocessImage)
%     params - (optional) struct with any subset of the fields:
%                .thresholdMethod  'otsu' | 'adaptive'  (default 'otsu')
%                .openRadius       disk radius for opening  (default 2)
%                .closeRadius      disk radius for closing  (default 5)
%                .minArea          min connected-component area in px
%                                  to keep                  (default 500)
%
%   Output:
%     mask   - H×W logical binary mask  (true = road)

    % ------------------------------------------------------------------ %
    % Default parameters
    % ------------------------------------------------------------------ %
    if nargin < 2 || isempty(params)
        params = struct();
    end
    if ~isfield(params, 'thresholdMethod'), params.thresholdMethod = 'otsu';  end
    if ~isfield(params, 'openRadius'),      params.openRadius      = 2;        end
    if ~isfield(params, 'closeRadius'),     params.closeRadius     = 5;        end
    if ~isfield(params, 'minArea'),         params.minArea         = 500;      end

    img = im2double(pre);

    % ------------------------------------------------------------------ %
    % Step 1 – Thresholding
    % ------------------------------------------------------------------ %
    switch lower(params.thresholdMethod)
        case 'adaptive'
            % Locally adaptive threshold (mean-based)
            T    = adaptthresh(img, 0.5, 'ForegroundPolarity', 'bright');
            bw   = imbinarize(img, T);
        otherwise
            % Global Otsu threshold
            level = graythresh(img);
            bw    = imbinarize(img, level);
    end

    % ------------------------------------------------------------------ %
    % Step 2 – Morphological opening (remove noise)
    % ------------------------------------------------------------------ %
    seOpen = strel('disk', params.openRadius);
    bw     = imopen(bw, seOpen);

    % ------------------------------------------------------------------ %
    % Step 3 – Morphological closing (bridge small gaps)
    % ------------------------------------------------------------------ %
    seClose = strel('disk', params.closeRadius);
    bw      = imclose(bw, seClose);

    % ------------------------------------------------------------------ %
    % Step 4 – Fill holes
    % ------------------------------------------------------------------ %
    bw = imfill(bw, 'holes');

    % ------------------------------------------------------------------ %
    % Step 5 – Remove small objects
    % ------------------------------------------------------------------ %
    mask = bwareaopen(bw, params.minArea);
end
