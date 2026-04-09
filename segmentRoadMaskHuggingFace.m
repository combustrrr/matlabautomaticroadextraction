function roadMask = segmentRoadMaskHuggingFace(img, params)
% segmentRoadMaskHuggingFace  Road segmentation using HuggingFace Inference API
%                              with pre-trained deep learning models.
%
%   roadMask = segmentRoadMaskHuggingFace(img)         uses default parameters
%   roadMask = segmentRoadMaskHuggingFace(img, params) uses caller-supplied parameters
%
%   Strategy
%   --------
%   This function calls the HuggingFace Inference API to perform semantic
%   segmentation using pre-trained models. The API returns a segmentation
%   map where each pixel is labeled with a class ID. Road pixels are
%   extracted by filtering for the appropriate class.
%
%   Models supported:
%     - nvidia/segformer-b5-finetuned-ade-640-640 (ADE20K, includes "road")
%     - facebook/mask2former-swin-large-ade-semantic (ADE20K, higher quality)
%     - nickmuchi/segformer-b4-finetuned-segments-sidewalk (Road + sidewalk)
%     - Bingsu/SegFormer-B0-trained-cityscapes (Cityscapes roads)
%
%   Inputs:
%     img    - H×W×3 RGB aerial/satellite image (uint8)
%     params - (optional) struct with any subset of the fields:
%                .hfToken       HuggingFace API token (required)
%                .modelUrl      HF model endpoint URL
%                .roadClassIDs  Class IDs to treat as "road" (vector)
%                .minArea       Min connected component area to keep
%                .closeRadius   Morphological closing radius
%
%   Output:
%     roadMask - H×W logical binary mask (true = road)
%
%   Setup
%   -----
%   1. Get a free HF token: https://huggingface.co/settings/tokens
%   2. Set the token in params.hfToken or in HF_TOKEN environment variable
%   3. Cost: Free up to ~30k calls/month
%
%   Examples
%   --------
%   % Using default model (SegFormer-B5 on ADE20K)
%   params.hfToken = 'hf_your_token_here';
%   roadMask = segmentRoadMaskHuggingFace(img, params);
%
%   % Using custom model
%   params.hfToken = 'hf_your_token_here';
%   params.modelUrl = 'https://api-inference.huggingface.co/models/facebook/mask2former-swin-large-ade-semantic';
%   roadMask = segmentRoadMaskHuggingFace(img, params);

    % =========================================================================
    % Default parameters
    % =========================================================================
    if nargin < 2 || isempty(params)
        params = struct();
    end

    % Get HF token from params or environment variable
    if ~isfield(params, 'hfToken') || isempty(params.hfToken)
        envToken = getenv('HF_TOKEN');
        if isempty(envToken)
            error('segmentRoadMaskHuggingFace:noToken', ...
                'HuggingFace token required. Set params.hfToken or HF_TOKEN environment variable.');
        end
        params.hfToken = envToken;
    end

    % Default model: SegFormer-B5 on ADE20K
    if ~isfield(params, 'modelUrl') || isempty(params.modelUrl)
        params.modelUrl = 'https://api-inference.huggingface.co/models/nvidia/segformer-b5-finetuned-ade-640-640';
    end

    % Default road class IDs for ADE20K dataset
    % ADE20K class 0 = "wall", class 1 = "building", etc.
    % Road is typically class 0 or varies by model
    % We'll use the returned segmentation and let user filter
    if ~isfield(params, 'roadClassIDs')
        params.roadClassIDs = [];  % Auto-detect from response
    end

    if ~isfield(params, 'minArea'),  params.minArea  = 100; end
    if ~isfield(params, 'closeRadius'), params.closeRadius = 2; end

    fprintf('   [HF] Calling HuggingFace API: %s\n', ...
            extractModelName(params.modelUrl));

    % =========================================================================
    % STEP 1: Convert image to PNG bytes
    % =========================================================================
    imgPath = tempname;
    imgPath = [imgPath '.png'];
    imwrite(img, imgPath);

    % Read image as bytes
    fid = fopen(imgPath, 'rb');
    imageBytes = fread(fid, 'uint8');
    fclose(fid);
    delete(imgPath);

    % =========================================================================
    % STEP 2: Call HuggingFace Inference API
    % =========================================================================
    options = weboptions( ...
        'RequestMethod', 'post', ...
        'MediaType', 'application/octet-stream', ...
        'Timeout', 60, ...
        'ContentType', 'image');

    % Set authorization header
    options.HeaderFields = struct( ...
        'Authorization', sprintf('Bearer %s', params.hfToken));

    try
        % Try to get segmentation image response
        response = webwrite(params.modelUrl, imageBytes, options);

        % =========================================================================
        % STEP 3: Process API response
        % =========================================================================
        % The response can be:
        % 1. An image (segmentation map) - returned as uint8 array
        % 2. A JSON with labels and scores
        % 3. An error message

        if isstruct(response)
            % JSON response with labels
            roadMask = processJSONResponse(response, img, params);
        else
            % Image response (segmentation map)
            roadMask = processImageResponse(response, img, params);
        end

        fprintf('   [HF] Segmentation complete: %d road pixels (%.2f%%)\n', ...
                sum(roadMask(:)), 100*sum(roadMask(:))/numel(roadMask));

    catch ME
        % Handle API errors gracefully
        fprintf('   [HF] API call failed: %s\n', ME.message);
        fprintf('   [HF] Falling back to classical segmentation\n');

        % Fallback to classical method
        roadMask = segmentRoadMaskImprovedV2Fallback(img, params);
    end

    % =========================================================================
    % STEP 4: Post-processing cleanup
    % =========================================================================
    % Remove small objects
    if params.minArea > 0
        roadMask = bwareaopen(roadMask, params.minArea);
    end

    % Fill holes
    roadMask = imfill(roadMask, 'holes');

    % Morphological closing to bridge small gaps
    if params.closeRadius > 0
        try
            se = strel('disk', params.closeRadius);
        catch
            se = strel('square', params.closeRadius * 2 + 1);
        end
        roadMask = imclose(roadMask, se);
    end

    % Remove small objects again
    if params.minArea > 0
        roadMask = bwareaopen(roadMask, params.minArea);
    end
end

% =========================================================================
% Helper functions
% =========================================================================

function roadMask = processImageResponse(response, img, params)
% Process segmentation map image response

    % The response is typically a segmentation map image
    % Convert to grayscale if RGB
    if size(response, 3) == 3
        segMap = rgb2gray(response);
    else
        segMap = response;
    end

    % If roadClassIDs not specified, try common road class IDs
    if isempty(params.roadClassIDs)
        % For ADE20K with SegFormer: try to auto-detect road class
        % Road class is typically one of the larger regions
        % Try common IDs: 0, 1, or look for largest homogeneous region
        roadClassIDs = findRoadClassIDs(segMap);
    else
        roadClassIDs = params.roadClassIDs;
    end

    % Create mask from road class IDs
    roadMask = false(size(segMap));
    for classID = roadClassIDs
        roadMask = roadMask | (segMap == classID);
    end
end

% -------------------------------------------------------------------------

function roadMask = processJSONResponse(response, img, params)
% Process JSON response with labels and scores

    % Response structure varies by model
    % Common format: array of objects with "label" and "mask" fields

    roadMask = false(size(img, 1), size(img, 2));

    % Check if response contains labels
    if isfield(response, 'label')
        % Single object response
        if contains(lower(response.label), 'road')
            % Decode base64 mask if present
            if isfield(response, 'mask')
                maskData = response.mask;
                if ischar(maskData)
                    % Base64 encoded
                    roadMask = decodeMask(maskData, size(img, 1), size(img, 2));
                end
            end
        end
    elseif iscell(response)
        % Array of label objects
        for i = 1:length(response)
            obj = response{i};
            if isstruct(obj) && isfield(obj, 'label')
                if contains(lower(obj.label), 'road')
                    if isfield(obj, 'mask')
                        maskData = obj.mask;
                        if ischar(maskData)
                            roadMask = roadMask | decodeMask(maskData, size(img, 1), size(img, 2));
                        end
                    end
                end
            end
        end
    end
end

% -------------------------------------------------------------------------

function roadClassIDs = findRoadClassIDs(segMap)
% Auto-detect road class IDs from segmentation map
% Strategy: Look for the largest homogeneous region with low variance
% (roads tend to be large connected regions)

    uniqueClasses = unique(segMap(:));

    % Calculate statistics for each class
    classStats = struct();
    for i = 1:length(uniqueClasses)
        classID = uniqueClasses(i);
        mask = (segMap == classID);
        area = sum(mask(:));

        % Skip very small regions
        if area < 1000
            continue;
        end

        % Calculate spatial coherence (roads are connected)
        [L, numComponents] = bwlabel(mask);
        if numComponents > 0
            largestComponent = max(accumarray(L(mask), 1));
            coherence = largestComponent / area;
        else
            coherence = 0;
        end

        classStats(i).classID = classID;
        classStats(i).area = area;
        classStats(i).coherence = coherence;
    end

    % Remove empty entries
    classStats = classStats([classStats.area] > 0);

    if isempty(classStats)
        % Fallback: use class 0
        roadClassIDs = 0;
        return;
    end

    % Score classes: prefer large, coherent regions
    areas = [classStats.area];
    coherences = [classStats.coherence];
    scores = (areas / max(areas)) + coherences;

    % Select top class (likely road)
    [~, bestIdx] = max(scores);
    roadClassIDs = classStats(bestIdx).classID;
end

% -------------------------------------------------------------------------

function roadMask = decodeMask(base64Str, height, width)
% Decode base64-encoded mask

    % Try to decode as base64 image
    try
        % Write to temp file and read
        tempImg = tempname;
        tempImg = [tempImg '.png'];

        % Decode base64 to bytes
        bytes = base64decode(base64Str);
        fid = fopen(tempImg, 'wb');
        fwrite(fid, bytes, 'uint8');
        fclose(fid);

        % Read image
        roadMask = imread(tempImg);
        delete(tempImg);

        % Convert to binary if needed
        if size(roadMask, 3) == 3
            roadMask = rgb2gray(roadMask);
        end
        roadMask = roadMask > 0;

    catch
        % Fallback: treat string as raw binary
        roadMask = false(height, width);
    end
end

% -------------------------------------------------------------------------

function modelName = extractModelName(modelUrl)
% Extract model name from URL for display
    parts = strsplit(modelUrl, '/');
    if length(parts) >= 2
        modelName = parts{end};
    else
        modelName = 'unknown';
    end
end

% -------------------------------------------------------------------------

function roadMask = segmentRoadMaskImprovedV2Fallback(img, params)
% Fallback to classical segmentation if API fails

    % Check if improved V2 exists
    if exist('segmentRoadMaskImprovedV2', 'file')
        roadMask = segmentRoadMaskImprovedV2(img, params);
    else
        % Ultimate fallback: simple Otsu thresholding
        grayImg = rgb2gray(im2double(img));
        level = graythresh(grayImg);
        roadMask = imbinarize(grayImg, level);
        roadMask = bwareaopen(roadMask, 100);
        roadMask = imfill(roadMask, 'holes');
    end
end

% -------------------------------------------------------------------------

function bytes = base64decode(base64Str)
% Simple base64 decoder
    % Use built-in if available
    if exist('matlab.net.base64decode', 'file')
        bytes = matlab.net.base64decode(base64Str);
    else
        % Fallback: try Java or Python
        try
            decoder = java.util.Base64.getDecoder();
            bytes = decoder.decode(base64Str);
        catch
            error('Base64 decoding not supported');
        end
    end
end
