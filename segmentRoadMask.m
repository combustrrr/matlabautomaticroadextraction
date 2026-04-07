function roadMask = segmentRoadMask(img, params)
% segmentRoadMask  Produce a binary road-area mask from a preprocessed
%                  grayscale aerial image.
%
%   roadMask = segmentRoadMask(img)         uses default parameters
%   roadMask = segmentRoadMask(img, params) uses caller-supplied parameters
%
%   Strategy
%   --------
%   Roads in aerial imagery tend to appear as bright, relatively uniform
%   regions compared with vegetation and shadows.  The function uses
%   Otsu-based global thresholding refined by a morphological clean-up
%   sequence that matches the module specification:
%     1. Global threshold (Otsu's method) to create an initial binary map.
%     2. Remove small objects – discard isolated non-road fragments
%        (fewer than minArea pixels).
%     3. Fill holes – ensure road polygons are solid and continuous.
%     4. (Optional) Morphological closing – bridge small gaps between
%        road segments (applied when closeRadius > 0).
%
%   To upgrade for higher accuracy (~95% pixel accuracy), replace the
%   thresholding block with Deep Learning Toolbox functions:
%     net      = load('unet_road.mat').net;
%     roadMask = semanticseg(img, net) == 'road';
%
%   Inputs:
%     img    - H×W preprocessed grayscale image (output of preprocessImage)
%     params - (optional) struct with any subset of the fields:
%                .thresholdMethod  'otsu' | 'adaptive'  (default 'otsu')
%                .minArea          min connected-component area in px
%                                  to keep                  (default 50)
%                .closeRadius      disk radius for closing  (default 0,
%                                  set > 0 to bridge gaps)
%
%   Output:
%     roadMask - H×W logical binary mask  (true = road)

    % ------------------------------------------------------------------ %
    % Default parameters
    % ------------------------------------------------------------------ %
    if nargin < 2 || isempty(params)
        params = struct();
    end
    if ~isfield(params, 'thresholdMethod'), params.thresholdMethod = 'otsu'; end
    if ~isfield(params, 'minArea'),         params.minArea         = 50;     end
    if ~isfield(params, 'closeRadius'),     params.closeRadius     = 0;      end

    img = im2double(img);

    % ------------------------------------------------------------------ %
    % Step 1 – Thresholding (binarization)
    % ------------------------------------------------------------------ %
    switch lower(params.thresholdMethod)
        case 'adaptive'
            % Locally adaptive threshold (mean-based)
            T        = adaptthresh(img, 0.5, 'ForegroundPolarity', 'bright');
            roadMask = imbinarize(img, T);
        otherwise
            % Global Otsu threshold – automatically finds optimal level
            level    = graythresh(img);
            roadMask = imbinarize(img, level);
    end

    % ------------------------------------------------------------------ %
    % Step 2 – Remove small isolated pixels that are not roads
    % ------------------------------------------------------------------ %
    roadMask = bwareaopen(roadMask, params.minArea);

    % ------------------------------------------------------------------ %
    % Step 3 – Fill internal holes to make road regions solid
    % ------------------------------------------------------------------ %
    roadMask = imfill(roadMask, 'holes');

    % ------------------------------------------------------------------ %
    % Step 4 – (Optional) Morphological closing to bridge small gaps
    % ------------------------------------------------------------------ %
    if params.closeRadius > 0
        seClose  = strel('disk', params.closeRadius);
        roadMask = imclose(roadMask, seClose);
    end
end
