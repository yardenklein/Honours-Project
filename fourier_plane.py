#!/usr/bin/env python3
"""
Quick Fourier-plane inspection:
- Loads uniform, cross, and single-pixel SLM1 inputs
- Captures camera frames
- Saves PNGs so you can check spot size and location
"""

import numpy as np
import cv2
import time
from pylablib.devices import Thorlabs
from slm import SLM

# --- settings ---
W, H = 1920, 1200
DLL_PATH = r"dll\\x64\\SLMFunc.dll"
DISPLAY_NO = 2
CAMERA_SERIAL = "21828"
EXPOSURE_S = 1.5e-3

SAVE_PREFIX = "fourier_check"

# --- open hardware ---
cam = Thorlabs.ThorlabsTLCamera(serial=CAMERA_SERIAL)
cam.set_exposure(EXPOSURE_S)
cam.start_acquisition()
slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH)
assert slm.open(), "Failed to open SLM"

def flush_frames(n=3):
    for _ in range(n):
        cam.wait_for_frame()
        cam.read_oldest_image()

def grab_frame(n_avg=5):
    frames = []
    for _ in range(n_avg):
        cam.wait_for_frame()
        frames.append(cam.read_oldest_image().astype(np.float64))
    return np.mean(frames, axis=0)

def save_frame(img, name):
    img_norm = img - img.min()
    img_norm /= (img_norm.max() + 1e-9)
    img8 = (img_norm * 255).astype(np.uint8)
    cv2.imwrite(f"{SAVE_PREFIX}_{name}.png", img8)

# --- patterns ---
patterns = {
    "uniform": np.full((H, W), 682, dtype=np.uint16),
    "cross":   np.full((H, W), 682, dtype=np.uint16),
    "pixel":   np.full((H, W), 682, dtype=np.uint16),
}

# add a cross
cx, cy = W//4, H//2   # rough center for SLM1 side
patterns["cross"][cy-50:cy+50, cx] = 1022
patterns["cross"][cy, cx-50:cx+50] = 1022

# add a single bright pixel
patterns["pixel"][cy, cx] = 1022

# --- capture each ---
for name, pat in patterns.items():
    slm.push_uint16(pat)
    time.sleep(0.1)
    flush_frames(3)
    img = grab_frame(10)
    save_frame(img, name)
    print(f"Saved {SAVE_PREFIX}_{name}.png")

# cleanup
cam.stop_acquisition()
cam.close()
slm.close()
