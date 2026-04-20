import sys
import os

try:
    from huggingface_hub import InferenceClient
    from PIL import Image
    import numpy as np
except ImportError:
    print("Missing required Python packages.")
    print("Please run: pip install huggingface-hub pillow numpy")
    sys.exit(1)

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
        print("Usage: python hf_segformer.py <input_img_path> <output_mask_path>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    token = os.environ.get("HF_TOKEN")
    if not token or token.strip() == "":
        print("Error: HF_TOKEN environment variable not set or empty.")
        # Create a blank fallback mask so pipeline doesn't crash, but report the error
        try:
            orig = Image.open(input_path)
            Image.fromarray(np.zeros((orig.height, orig.width), dtype=np.uint8)).save(output_path)
        except Exception:
            pass
        sys.exit(1)

    try:
        client = InferenceClient(provider="auto", api_key=token)
        model_id = "nvidia/segformer-b5-finetuned-ade-640-640"

        import time
        max_retries = 3
        result_list = None
        for attempt in range(max_retries):
            try:
                result_list = client.image_segmentation(input_path, model=model_id)
                break
            except Exception as e:
                print(f"HF API attempt {attempt+1} failed: {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2)

        road_mask_np = None

        # Result list is a list of dictionaries with 'label' and 'mask' (PIL Image)
        for item in result_list:
            label = item.get('label', '').lower()
            # ADE20K labels for roads and drivable surfaces:
            if any(k in label for k in ['road', 'route', 'street', 'highway', 'path', 'track', 'earth', 'dirt', 'runway', 'trail']):
                mask = item['mask']
                # Convert PIL image to numpy array (usually 255 for the label, 0 otherwise)
                mask_np = np.array(mask)

                if road_mask_np is None:
                    road_mask_np = mask_np
                else:
                    # Combine multiple road-like labels just in case
                    road_mask_np = np.maximum(road_mask_np, mask_np)

        if road_mask_np is None:
            # No road found by model, save black mask
            orig = Image.open(input_path)
            road_mask_np = np.zeros((orig.height, orig.width), dtype=np.uint8)
        else:
            # Ensure it's purely binary (0 or 255)
            road_mask_np = (road_mask_np > 0).astype(np.uint8) * 255

        out_mask = Image.fromarray(road_mask_np)
        out_mask.save(output_path)

    except Exception as e:
        print(f"Error during Hugging Face API inference: {str(e)}")
        # Save a blank mask as fallback
        try:
            orig = Image.open(input_path)
            Image.fromarray(np.zeros((orig.height, orig.width), dtype=np.uint8)).save(output_path)
        except:
            pass
        sys.exit(1)

if __name__ == "__main__":
    main()
