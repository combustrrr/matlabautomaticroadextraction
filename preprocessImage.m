function pre = preprocessImage(img, sigma)
% preprocessImage  Convert an RGB aerial image to a preprocessed grayscale
%                  image suitable for road segmentation.
%
%   pre = preprocessImage(img)         uses default Gaussian sigma = 2
%   pre = preprocessImage(img, sigma)  uses the supplied sigma value
%
%   Steps performed:
%     1. Convert RGB to grayscale (if the input has 3 channels).
%     2. Histogram equalization to enhance contrast and make faint road
%        pixels more distinct (uses MATLAB's histeq).
%     3. Gaussian smoothing (sigma ≈ 2) to reduce noise and smooth out
%        small textures (~3-5 px) that could confuse edge detectors.
%
%   Inputs:
%     img   - H×W×3 uint8 RGB image  (or H×W grayscale)
%     sigma - Standard deviation for the Gaussian kernel (default 2)
%
%   Output:
%     pre   - H×W uint8 preprocessed grayscale image

    if nargin < 2 || isempty(sigma)
        sigma = 2;
    end

    % ------------------------------------------------------------------ %
    % Step 1 – Grayscale conversion
    % ------------------------------------------------------------------ %
    if size(img, 3) == 3
        gray = rgb2gray(img);
    else
        gray = img;
    end

    % ------------------------------------------------------------------ %
    % Step 2 – Histogram equalization to enhance contrast
    % ------------------------------------------------------------------ %
    enhanced = histeq(gray);

    % ------------------------------------------------------------------ %
    % Step 3 – Gaussian smoothing to reduce noise
    % (sigma chosen to smooth small textures and salt-and-pepper noise)
    % ------------------------------------------------------------------ %
    % Use imfilter with Gaussian kernel for Octave compatibility
    if exist('imgaussfilt', 'file')
        pre = imgaussfilt(enhanced, sigma);
    else
        % Create Gaussian kernel and apply filtering
        kernelSize = 2 * ceil(3 * sigma) + 1;
        [x, y] = meshgrid(-kernelSize:kernelSize, -kernelSize:kernelSize);
        kernel = exp(-(x.^2 + y.^2) / (2 * sigma^2));
        kernel = kernel / sum(kernel(:));
        pre = uint8(imfilter(double(enhanced), kernel, 'replicate'));
    end
end
