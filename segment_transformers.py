#!/usr/bin/env python3
"""
HuggingFace Transformers-based semantic segmentation.
Called from MATLAB/Octave to perform road segmentation.

Usage:
    python segment_transformers.py <input_image> <output_mask> <model_key>

Models:
    segformer-b5-ade        - nvidia/segformer-b5-finetuned-ade-640-640
    mask2former-ade         - facebook/mask2former-swin-large-ade-semantic
    segformer-b0-cityscapes - nvidia/segformer-b0-finetuned-cityscapes-768-768
"""

import sys
import os
import numpy as np
from PIL import Image

# Model configurations
MODELS = {
    'segformer-b5-ade': {
        'name': 'nvidia/segformer-b5-finetuned-ade-640-640',
        'description': 'SegFormer-B5 on ADE20K (fast, includes road)',
        'road_class_names': ['road']
    },
    'mask2former-ade': {
        'name': 'facebook/mask2former-swin-large-ade-semantic',
        'description': 'Mask2Former on ADE20K (high quality)',
        'road_class_names': ['road']
    },
    'segformer-b0-cityscapes': {
        'name': 'nvidia/segformer-b0-finetuned-cityscapes-768-768',
        'description': 'SegFormer-B0 on Cityscapes (road-specific)',
        'road_class_names': ['road']
    }
}

def segment_with_pipeline(image_path, model_key):
    """Segment image using transformers pipeline."""
    from transformers import pipeline

    model_info = MODELS[model_key]
    model_name = model_info['name']

    print(f"   [HF-Transformers] Loading pipeline: {model_name}")

    # Create pipeline
    pipe = pipeline("image-segmentation", model=model_name)

    # Load image
    image = Image.open(image_path).convert("RGB")
    original_size = image.size  # (width, height)
    print(f"   [HF-Transformers] Image size: {original_size}")

    # Run segmentation
    print(f"   [HF-Transformers] Running segmentation...")
    results = pipe(image)

    return results, original_size

def process_results(results, original_size, model_key):
    """
    Process pipeline results into binary road mask.

    Pipeline returns list of dicts with keys:
    - 'label': class name (e.g., "road")
    - 'score': confidence (may be None)
    - 'mask': PIL Image mask
    """
    # Create empty mask
    road_mask = np.zeros((original_size[1], original_size[0]), dtype=np.uint8)

    # Road-related keywords
    road_keywords = ['road', 'street', 'pavement', 'asphalt', 'sidewalk', 'path', 'driveway']

    print(f"   [HF-Transformers] Found {len(results)} segments")

    for item in results:
        label = item.get('label', '').lower()
        mask_img = item.get('mask')
        score = item.get('score')

        if mask_img is None:
            continue

        # Check if this is road-related
        is_road = any(keyword in label for keyword in road_keywords)

        if is_road:
            # Convert mask to numpy array
            mask_array = np.array(mask_img) > 0
            road_mask[mask_array] = 1

            score_str = f"{score:.3f}" if score is not None else "N/A"
            print(f"   [HF-Transformers] ✓ Road class: '{label}' (score: {score_str})")

    return road_mask

def main():
    if len(sys.argv) < 4:
        print("Usage: python segment_transformers.py <input_image> <output_mask> <model_key>")
        print("Available models:")
        for key, info in MODELS.items():
            print(f"  {key}: {info['name']}")
        sys.exit(1)

    input_image = sys.argv[1]
    output_mask = sys.argv[2]
    model_key = sys.argv[3]

    # Validate model key
    if model_key not in MODELS:
        print(f"Error: Unknown model '{model_key}'")
        print("Available models:")
        for key in MODELS.keys():
            print(f"  {key}")
        sys.exit(1)

    # Check if input image exists
    if not os.path.exists(input_image):
        print(f"Error: Input image not found: {input_image}")
        sys.exit(1)

    try:
        # Run segmentation
        results, original_size = segment_with_pipeline(input_image, model_key)

        # Process results to get binary road mask
        road_mask = process_results(results, original_size, model_key)

        # Count road pixels
        road_pixels = np.sum(road_mask > 0)
        total_pixels = road_mask.shape[0] * road_mask.shape[1]
        print(f"   [HF-Transformers] Road pixels: {road_pixels} ({100*road_pixels/total_pixels:.2f}%)")

        # Save mask as PNG (0 or 255)
        mask_img = Image.fromarray((road_mask * 255).astype(np.uint8), mode='L')
        mask_img.save(output_mask)
        print(f"   [HF-Transformers] Mask saved to: {output_mask}")

    except Exception as e:
        print(f"   [HF-Transformers] Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
