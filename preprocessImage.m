function pre = preprocessImage(img, sigma)
% preprocessImage  Convert an RGB aerial image to a preprocessed grayscale
%                  image suitable for road segmentation.
%
%   pre = preprocessImage(img)         uses default Gaussian sigma = 1.5
%   pre = preprocessImage(img, sigma)  uses the supplied sigma value
%
%   Steps performed:
%     1. Convert RGB to grayscale (if the input has 3 channels).
%     2. Apply Gaussian smoothing to suppress sensor noise.
%     3. Apply contrast-limited adaptive histogram equalisation (CLAHE)
%        to enhance local contrast between road and non-road regions.
%
%   Inputs:
%     img   - H×W×3 uint8 RGB image  (or H×W grayscale)
%     sigma - Standard deviation for the Gaussian kernel (default 1.5)
%
%   Output:
%     pre   - H×W uint8 preprocessed grayscale image

    if nargin < 2 || isempty(sigma)
        sigma = 1.5;
    end

    % ------------------------------------------------------------------ %
    % Step 1 – Grayscale conversion
    % ------------------------------------------------------------------ %
    if size(img, 3) == 3
        gray = rgb2gray(img);
    else
        gray = img;
    end
    gray = im2double(gray);

    % ------------------------------------------------------------------ %
    % Step 2 – Gaussian smoothing
    % ------------------------------------------------------------------ %
    kernelRadius = ceil(3 * sigma);
    kernelSize   = 2 * kernelRadius + 1;
    gKernel      = fspecial('gaussian', kernelSize, sigma);
    smoothed     = imfilter(gray, gKernel, 'replicate');

    % ------------------------------------------------------------------ %
    % Step 3 – CLAHE contrast enhancement
    % ------------------------------------------------------------------ %
    enhanced = adapthisteq(smoothed, 'ClipLimit', 0.02, 'NumTiles', [8 8]);

    pre = im2uint8(enhanced);
end
