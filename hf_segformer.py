import sys
import os
import logging

try:
    from huggingface_hub import InferenceClient
    from PIL import Image
    import numpy as np
except ImportError:
    print("Missing required Python packages.")
    print("Please run: pip install huggingface-hub pillow numpy")
    sys.exit(1)

# Configure detailed logging for diagnostics
logging.basicConfig(
    level=logging.DEBUG,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('hf_segformer.log', mode='a')
    ]
)
logger = logging.getLogger(__name__)

def load_env():
    if os.path.exists(".env"):
        with open(".env", "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    if "=" in line:
                        k, v = line.split("=", 1)
                        os.environ[k.strip()] = v.strip()

def main():
    load_env()
    if len(sys.argv) < 3:
        logger.error("Usage: python hf_segformer.py <input_img_path> <output_mask_path>")
        print("Usage: python hf_segformer.py <input_img_path> <output_mask_path>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    logger.info(f"Processing: {input_path} → {output_path}")

    token = os.environ.get("HF_TOKEN")
    if not token or token.strip() == "":
        logger.error("HF_TOKEN environment variable not set or empty")
        print("Error: HF_TOKEN environment variable not set or empty.")
        # Create a blank fallback mask so pipeline doesn't crash, but report the error
        try:
            orig = Image.open(input_path)
            Image.fromarray(np.zeros((orig.height, orig.width), dtype=np.uint8)).save(output_path)
            logger.warning(f"Saved blank mask fallback to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save fallback mask: {e}")
            pass
        sys.exit(1)

    try:
        logger.info("Initializing Hugging Face Inference Client...")
        client = InferenceClient(provider="auto", api_key=token)
        model_id = "nvidia/segformer-b5-finetuned-ade-640-640"
        logger.info(f"Using model: {model_id}")

        import time
        max_retries = 3
        result_list = None
        for attempt in range(max_retries):
            try:
                logger.info(f"HF API call attempt {attempt+1}/{max_retries}...")
                result_list = client.image_segmentation(input_path, model=model_id)
                logger.info(f"HF API succeeded. Result contains {len(result_list)} segments.")
                break
            except Exception as e:
                logger.warning(f"HF API attempt {attempt+1} failed: {e}")
                if attempt == max_retries - 1:
                    logger.error(f"All {max_retries} HF API attempts failed")
                    raise
                time.sleep(2)

        road_mask_np = None
        matched_labels = []

        # Result list is a list of dictionaries with 'label' and 'mask' (PIL Image)
        logger.info(f"Analyzing {len(result_list)} segmentation results...")
        for idx, item in enumerate(result_list):
            label = item.get('label', '').lower()
            logger.debug(f"  Segment {idx}: label={label}")
            # ADE20K labels for roads and drivable surfaces:
            if any(k in label for k in ['road', 'route', 'street', 'highway', 'path', 'track', 'earth', 'dirt', 'runway', 'trail', 'pavement', 'asphalt']):
                matched_labels.append(label)
                mask = item['mask']
                # Convert PIL image to numpy array (usually 255 for the label, 0 otherwise)
                mask_np = np.array(mask)
                pixels = np.sum(mask_np > 0)
                logger.info(f"  ✓ Matched road-like label: '{label}' ({pixels} pixels)")

                if road_mask_np is None:
                    road_mask_np = mask_np
                else:
                    # Combine multiple road-like labels just in case
                    road_mask_np = np.maximum(road_mask_np, mask_np)

        if road_mask_np is None:
            # No road found by model, save black mask
            logger.warning(f"No road-like labels found in segmentation results")
            logger.debug(f"Available labels: {[item.get('label', 'unknown').lower() for item in result_list]}")
            orig = Image.open(input_path)
            road_mask_np = np.zeros((orig.height, orig.width), dtype=np.uint8)
            logger.info(f"Saved blank road mask (no roads detected)")
        else:
            # Ensure it's purely binary (0 or 255)
            road_mask_np = (road_mask_np > 0).astype(np.uint8) * 255
            total_pixels = np.sum(road_mask_np > 0)
            logger.info(f"Combined road mask: {total_pixels} pixels identified as road")

        out_mask = Image.fromarray(road_mask_np)
        out_mask.save(output_path)
        logger.info(f"Successfully saved road mask to {output_path}")

    except Exception as e:
        logger.error(f"Error during Hugging Face API inference: {str(e)}", exc_info=True)
        print(f"Error during Hugging Face API inference: {str(e)}")
        # Save a blank mask as fallback
        try:
            orig = Image.open(input_path)
            Image.fromarray(np.zeros((orig.height, orig.width), dtype=np.uint8)).save(output_path)
            logger.warning(f"Saved blank fallback mask to {output_path} due to error")
        except Exception as fallback_error:
            logger.error(f"Failed to save fallback mask: {fallback_error}")
            pass
        sys.exit(1)

if __name__ == "__main__":
    main()
