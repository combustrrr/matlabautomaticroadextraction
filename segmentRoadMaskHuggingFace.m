function roadMask = segmentRoadMaskHuggingFace(img, params)
% segmentRoadMaskHuggingFace  Road segmentation using HuggingFace Transformers
%                              library via Python subprocess.
%
%   roadMask = segmentRoadMaskHuggingFace(img, params)
%
%   Strategy
%   --------
%   This function calls a Python script that uses the HuggingFace
%   `transformers` library to perform semantic segmentation.
%
%   Models supported:
%     - segformer-b5-ade:         nvidia/segformer-b5-finetuned-ade-640-640
%     - mask2former-ade:          facebook/mask2former-swin-large-ade-semantic
%     - segformer-b0-cityscapes:  nvidia/segformer-b0-finetuned-cityscapes-768-768
%
%   Requirements:
%     - Python 3.x
%     - transformers library: pip install transformers torch torchvision
%     - PIL/Pillow: pip install Pillow
%
%   Inputs:
%     img    - H×W×3 RGB aerial/satellite image (uint8)
%     params - struct with parameters:
%                .modelKey   Model identifier (see above)
%                .minArea    Min connected component area to keep
%                .closeRadius Morphological closing radius
%
%   Output:
%     roadMask - H×W logical binary mask (true = road)
%
%   Setup
%   -----
%   1. Install dependencies:
%      pip install transformers torch torchvision Pillow
%   2. First run will download the model (~100-500 MB)
%   3. Subsequent runs use cached model (no download)

    % =========================================================================
    % Default parameters
    % =========================================================================
    if nargin < 2 || isempty(params)
        params = struct();
    end

    % Default model: SegFormer-B5 on ADE20K
    if ~isfield(params, 'modelKey') || isempty(params.modelKey)
        params.modelKey = 'segformer-b5-ade';
    end

    if ~isfield(params, 'minArea'),    params.minArea    = 100; end
    if ~isfield(params, 'closeRadius'), params.closeRadius = 2;  end

    fprintf('   [HF] Using Transformers model: %s\n', params.modelKey);

    % =========================================================================
    % STEP 1: Save image to temporary file
    % =========================================================================
    tempImgPath = [tempname '.png'];
    imwrite(img, tempImgPath);
    tempMaskPath = [tempname '_mask.png'];

    % =========================================================================
    % STEP 2: Call Python segmentation script
    % =========================================================================
    scriptPath = fullfile(fileparts(mfilename('fullpath')), 'segment_transformers.py');

    if ~exist(scriptPath, 'file')
        error('segmentRoadMaskHuggingFace:noScript', ...
            'Python script not found: %s\nPlease ensure segment_transformers.py is in the same directory.', ...
            scriptPath);
    end

    % Build Python command
    pythonCmd = sprintf('python3 "%s" "%s" "%s" "%s"', ...
        scriptPath, tempImgPath, tempMaskPath, params.modelKey);

    fprintf('   [HF] Running: %s\n', params.modelKey);

    try
        % Execute Python script
        [status, cmdout] = system(pythonCmd);

        % Display output
        fprintf('%s', cmdout);

        if status ~= 0
            error('segmentRoadMaskHuggingFace:pythonFailed', ...
                'Python script failed with status %d', status);
        end

    catch ME
        % Clean up temp files
        if exist(tempImgPath, 'file'), delete(tempImgPath); end
        if exist(tempMaskPath, 'file'), delete(tempMaskPath); end

        fprintf('   [HF] Transformers call failed: %s\n', ME.message);
        fprintf('   [HF] Falling back to classical segmentation\n');

        % Fallback to classical method
        roadMask = segmentRoadMaskImprovedV2Fallback(img, params);
        return;
    end

    % =========================================================================
    % STEP 3: Load result mask
    % =========================================================================
    if ~exist(tempMaskPath, 'file')
        error('segmentRoadMaskHuggingFace:noOutput', 'Mask file not generated');
    end

    maskImg = imread(tempMaskPath);

    % Clean up temp files
    delete(tempImgPath);
    delete(tempMaskPath);

    % Convert to binary mask
    % Note: imread may already return logical for grayscale PNGs
    if islogical(maskImg)
        % Already binary - use directly
        roadMask = maskImg;
    elseif size(maskImg, 3) == 3
        % RGB image - convert to grayscale then threshold
        maskGray = rgb2gray(maskImg);
        roadMask = maskGray > 127;
    else
        % Grayscale - threshold at midpoint
        roadMask = maskImg > 127;
    end

    fprintf('   [HF] Segmentation complete: %d road pixels (%.2f%%)\n', ...
            sum(roadMask(:)), 100*sum(roadMask(:))/numel(roadMask));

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

function roadMask = segmentRoadMaskImprovedV2Fallback(img, params)
% Fallback to classical segmentation if Python/Transformers fails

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
