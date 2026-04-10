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

    % =========================================================================
    % STEP 2: Try persistent server first (model loaded once), fallback to subprocess
    % =========================================================================
    serverPort = 18789;
    usedServer = false;

    % Try connecting to the persistent server
    try
        t = tcpip('127.0.0.1', serverPort);
        t.Timeout = 60;
        fopen(t);
        fprintf(t, '%s\n', tempImgPath);
        usedServer = true;

        % Read response header: OK <road_pixels> <total_pixels>
        headerLine = fgets(t);
        headerParts = strsplit(strtrim(headerLine));

        if strcmp(headerParts{1}, 'ERR')
            errorMsg = strjoin(headerParts(2:end), ' ');
            fprintf('   [HF] Server error: %s\n', errorMsg);
            fprintf('   [HF] Falling back to subprocess mode\n');
            fclose(t);
            delete(t);
            usedServer = false;
        else
            % Parse: OK <road_pixels> <total_pixels>
            roadPixels = str2double(headerParts{2});
            totalPixels = str2double(headerParts{3});
            fprintf('   [HF] Server: %d road pixels (%.2f%%)\n', ...
                    roadPixels, 100 * roadPixels / totalPixels);

            % Read output mask file path
            maskFilePath = strtrim(fgets(t));

            % Read DONE marker
            doneLine = strtrim(fgets(t));
            if ~strcmp(doneLine, 'DONE')
                warning('segmentRoadMaskHuggingFace:protocol', ...
                    'Unexpected server response: %s', doneLine);
            end
            fclose(t);
            delete(t);

            % Load the mask directly (no base64 needed)
            if ~exist(maskFilePath, 'file')
                error('segmentRoadMaskHuggingFace:noServerOutput', ...
                    'Server did not produce output file: %s', maskFilePath);
            end
            maskImg = imread(maskFilePath);
            delete(maskFilePath);  % Clean up server's temp file
            delete(tempImgPath);
        end

    catch ME
        % Server not available or connection failed — fall through to subprocess
        if exist('t', 'var')
            try, fclose(t); delete(t); catch, end
        end
        usedServer = false;
    end

    % ── Fallback: subprocess mode (loads model every time) ────────────────────
    if ~usedServer
        fprintf('   [HF] No server found — using subprocess mode\n');
        fprintf('   [HF] TIP: Run server once for faster processing:\n');
        fprintf('   [HF]   python3 segment_transformers_server.py %s %d &\n', params.modelKey, serverPort);

        scriptPath = fullfile(fileparts(mfilename('fullpath')), 'segment_transformers.py');

        if ~exist(scriptPath, 'file')
            delete(tempImgPath);
            error('segmentRoadMaskHuggingFace:noScript', ...
                'Python script not found: %s\nPlease ensure segment_transformers.py is in the same directory.', ...
                scriptPath);
        end

        tempMaskPath = [tempname '_mask.png'];
        pythonCmd = sprintf('python3 "%s" "%s" "%s" "%s"', ...
            scriptPath, tempImgPath, tempMaskPath, params.modelKey);

        try
            [status, cmdout] = system(pythonCmd);
            fprintf('%s', cmdout);

            if status ~= 0
                error('segmentRoadMaskHuggingFace:pythonFailed', ...
                    'Python script failed with status %d', status);
            end

            maskImg = imread(tempMaskPath);
            delete(tempImgPath);
            delete(tempMaskPath);

        catch ME
            delete(tempImgPath);
            if exist('tempMaskPath', 'var') && exist(tempMaskPath, 'file')
                delete(tempMaskPath);
            end

            fprintf('   [HF] Transformers call failed: %s\n', ME.message);
            fprintf('   [HF] Falling back to classical segmentation\n');
            roadMask = segmentRoadMaskImprovedV2Fallback(img, params);
            return;
        end
    end

    % =========================================================================
    % CRITICAL FIX: Handle Octave/MATLAB PNG loading behavior
    % =========================================================================
    % When Octave/MATLAB loads a grayscale PNG with values 0 and 255,
    % it may AUTO-CONVERT to logical (0 or 1). We need to handle both cases:
    %   - uint8 with values 0 and 255 (expected)
    %   - logical with values 0 and 1 (Octave auto-conversion)
    
    if islogical(maskImg)
        % Already converted to logical by PNG loader - use directly
        roadMask = maskImg;
        fprintf('   [HF] Mask loaded as logical (auto-converted by PNG loader)\n');
        
    elseif size(maskImg, 3) == 3
        % RGB image - convert to grayscale then threshold
        maskGray = rgb2gray(maskImg);
        % Handle both 0-255 and 0-1 ranges
        if isinteger(maskGray)
            roadMask = maskGray > 127;
        else
            roadMask = maskGray > 0.5;
        end
        fprintf('   [HF] Converted RGB mask to grayscale\n');
        
    else
        % Grayscale uint8/int - threshold at midpoint
        if isinteger(maskImg)
            % Integer type: threshold at 127 (midpoint of 0-255)
            roadMask = maskImg > 127;
        else
            % Double type: threshold at 0.5
            roadMask = maskImg > 0.5;
        end
        fprintf('   [HF] Thresholded grayscale mask\n');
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
