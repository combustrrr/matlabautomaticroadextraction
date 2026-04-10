#!/usr/bin/env python3
"""
Persistent HuggingFace segmentation server.
Loads the model ONCE, then processes images via simple TCP requests.

Usage:
    python3 segment_transformers_server.py <model_key> [port]

Example:
    python3 segment_transformers_server.py segformer-b5-ade 18789

Protocol (simple text-based):
    Client sends: <image_path>\n
    Server replies:
        Line 1: OK <road_pixels> <total_pixels>\n
        Line 2: <output_mask_path>\n
        Line 3: DONE\n
    On error:
        Line 1: ERR <message>\n
        Line 2: DONE\n
"""

import sys
import os
import socket
import tempfile
import numpy as np
from PIL import Image

# ─── Model configurations ───────────────────────────────────────────────────
MODELS = {
    'segformer-b5-ade': {
        'name': 'nvidia/segformer-b5-finetuned-ade-640-640',
    },
    'mask2former-ade': {
        'name': 'facebook/mask2former-swin-large-ade-semantic',
    },
    'segformer-b0-cityscapes': {
        'name': 'nvidia/segformer-b0-finetuned-cityscapes-768-768',
    }
}

ROAD_KEYWORDS = ['road', 'street', 'pavement', 'asphalt', 'sidewalk', 'path', 'driveway']

# ─── Global pipeline (loaded once) ──────────────────────────────────────────
_pipe = None

def load_pipeline(model_key):
    """Load the HuggingFace pipeline model (once at startup)."""
    global _pipe
    import sys
    from transformers import pipeline
    model_name = MODELS[model_key]['name']
    print(f"[HF-Server] Loading model: {model_name} ...", flush=True)
    print(f"[HF-Server] This happens ONCE. Subsequent images will be fast.", flush=True)
    print(f"[HF-Server] Downloading/caching model from HuggingFace (first run only)...", flush=True)
    _pipe = pipeline("image-segmentation", model=model_name)
    print(f"[HF-Server] Model loaded successfully. Ready to accept images.", flush=True)

def process_image(image_path):
    """Run segmentation on a single image. Returns (road_mask_np, original_size)."""
    image = Image.open(image_path).convert("RGB")
    w, h = image.size

    results = _pipe(image)

    road_mask = np.zeros((h, w), dtype=np.uint8)
    for item in results:
        label = item.get('label', '').lower()
        mask_img = item.get('mask')
        if mask_img is None:
            continue
        is_road = any(kw in label for kw in ROAD_KEYWORDS)
        if is_road:
            mask_array = np.array(mask_img) > 0
            road_mask[mask_array] = 1

    return road_mask, (w, h)

def handle_client(conn, addr):
    """Handle one client connection."""
    out_mask_path = None
    try:
        # Read image path (text line)
        data = b''
        while True:
            chunk = conn.recv(4096)
            if not chunk:
                break
            data += chunk
            if b'\n' in data:
                break

        image_path = data.decode('utf-8').strip()

        if not image_path or not os.path.exists(image_path):
            reply = f"ERR File not found: {image_path}\nDONE\n"
            conn.sendall(reply.encode())
            return

        print(f"[HF-Server] Processing: {os.path.basename(image_path)}")
        road_mask, (w, h) = process_image(image_path)

        road_pixels = int(np.sum(road_mask > 0))
        total_pixels = road_mask.shape[0] * road_mask.shape[1]

        # Save mask to a predictable temp file
        out_mask_path = tempfile.mktemp(suffix='_mask.png')
        mask_img = Image.fromarray((road_mask * 255).astype(np.uint8), mode='L')
        mask_img.save(out_mask_path)

        # Send response
        reply = f"OK {road_pixels} {total_pixels}\n{out_mask_path}\nDONE\n"
        conn.sendall(reply.encode())

        print(f"[HF-Server] → {road_pixels} road pixels ({100*road_pixels/total_pixels:.2f}%)")

    except Exception as e:
        try:
            conn.sendall(f"ERR {e}\nDONE\n".encode())
        except:
            pass
        print(f"[HF-Server] Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        conn.close()

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 segment_transformers_server.py <model_key> [port]")
        print("Available models:")
        for key in MODELS:
            print(f"  {key}")
        sys.exit(1)

    model_key = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 18789

    if model_key not in MODELS:
        print(f"Error: Unknown model '{model_key}'")
        sys.exit(1)

    # Load model ONCE
    load_pipeline(model_key)

    # Start TCP server
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('127.0.0.1', port))
    server.listen(5)

    print(f"[HF-Server] Listening on 127.0.0.1:{port}")
    print(f"[HF-Server] Send image path followed by newline to process.")
    print(f"[HF-Server] Press Ctrl+C to stop.\n")

    try:
        while True:
            conn, addr = server.accept()
            handle_client(conn, addr)
    except KeyboardInterrupt:
        print("\n[HF-Server] Shutting down.")
        server.close()

if __name__ == '__main__':
    main()
