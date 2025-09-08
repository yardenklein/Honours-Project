#!/usr/bin/env python3
"""
Find camera ROI for SLM1 by toggling SLM1 between two greys and
thresholding the per-pixel change. Saves:
  - ROI mask: roi_cam.npy
  - Difference preview: diff_preview.png
  - ROI overlay preview: roi_overlay.png
"""

import os
import time
import numpy as np
import cv2
from screeninfo import get_monitors
from scipy.ndimage import (binary_opening, binary_closing, binary_erosion,
                           generate_binary_structure, label)
from pylablib.devices import Thorlabs

# ------------------------------------------------------------
# User settings
# ------------------------------------------------------------
SLM_W, SLM_H = 1920, 1200          # SLM resolution (width, height)
DISPLAY_INDEX = 1                  # which monitor has the SLM (0 = primary)
CAMERA_SERIAL = "21828"            # your Thorlabs TLCamera serial
EXPOSURE_S = 0.05e-3               # camera exposure in seconds
AVG_FRAMES = 30                    # average N frames per capture

# Choose two far-apart greys inside the SLM1 region
G_LOW  = 684
G_HIGH = 200
G_BLACK = 684                     # code outside SLM1 region to keep dark

# If you have an SLM1 mask file, set path here
SLM1_CSV = r"Generated SLM Patterns\SLM1.csv"
SLM1_CSV_VALUE = 1022              # value in CSV that marks SLM1 pixels
ATOL_FOR_CSV = 1                   # tolerance when matching CSV values

# Threshold fraction for difference map
THR_FRAC = 0.3

# Optional settle time after changing the pattern
SETTLE_S = 0.03

# ------------------------------------------------------------
# Helpers: SLM display via HDMI using OpenCV
# ------------------------------------------------------------
def make_slm_window(title="SLM"):
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    mons = get_monitors()
    if DISPLAY_INDEX < 0 or DISPLAY_INDEX >= len(mons):
        raise RuntimeError(f"DISPLAY_INDEX {DISPLAY_INDEX} out of range; found {len(mons)} monitors")
    mon = mons[DISPLAY_INDEX]
    cv2.moveWindow(title, mon.x, mon.y)
    cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    return title

def show_pattern_uint10(win, g_uint10):
    img10 = g_uint10.astype(np.uint16)
    img8 = (img10 >> 2).astype(np.uint8)   # scale 10-bit to 8-bit
    cv2.imshow(win, img8)
    cv2.waitKey(1)

# ------------------------------------------------------------
# Build SLM1 mask in SLM coordinates (True inside SLM1)
# ------------------------------------------------------------
def build_slm1_mask():
    if SLM1_CSV and os.path.isfile(SLM1_CSV):
        arr = np.genfromtxt(
            SLM1_CSV,
            delimiter=",",
            skip_header=1,
            usecols=range(1, SLM_W+1),
            max_rows=SLM_H
        )
        if arr.shape != (SLM_H, SLM_W):
            raise RuntimeError(f"After trimming, SLM1_CSV shape {arr.shape} != ({SLM_H},{SLM_W})")
        M = np.isclose(arr, SLM1_CSV_VALUE, atol=ATOL_FOR_CSV)
    if not M.any():
        raise RuntimeError("SLM1 mask is empty. Check CSV or circle params.")
    return M

def frame_with_slm1_grey(M, grey_code):
    g = np.full((SLM_H, SLM_W), G_BLACK, dtype=np.uint16)
    g[M] = np.uint16(grey_code)
    return g

# ------------------------------------------------------------
# Camera helpers
# ------------------------------------------------------------
def open_camera(serial, exposure_s):
    cam = Thorlabs.ThorlabsTLCamera(serial=serial)
    cam.set_exposure(exposure_s)
    cam.start_acquisition()
    return cam

def close_camera(cam):
    try: cam.stop_acquisition()
    except Exception: pass
    try: cam.close()
    except Exception: pass

def flush_frames(cam, n=2):
    for _ in range(n):
        cam.wait_for_frame()
        cam.read_oldest_image()

def grab_avg_image(cam, n_avg=AVG_FRAMES):
    frames = []
    for _ in range(n_avg):
        cam.wait_for_frame()
        img = cam.read_oldest_image().astype(np.float64)
        frames.append(img)
    return np.mean(frames, axis=0)

# ------------------------------------------------------------
# Build ROI on the camera by differencing two SLM1 greys
# ------------------------------------------------------------
def build_camera_roi(win, M_slm, cam, g_low=G_LOW, g_high=G_HIGH, thr_frac=THR_FRAC):
    # show low pattern
    show_pattern_uint10(win, frame_with_slm1_grey(M_slm, g_low))
    flush_frames(cam, 2)
    time.sleep(SETTLE_S)
    I_low = grab_avg_image(cam, AVG_FRAMES)

    # show high pattern
    show_pattern_uint10(win, frame_with_slm1_grey(M_slm, g_high))
    flush_frames(cam, 2)
    time.sleep(SETTLE_S)
    I_high = grab_avg_image(cam, AVG_FRAMES)

    D = np.abs(I_high - I_low)
    thr = float(thr_frac * D.max())
    M_cam = D > thr

    # clean up mask
    st = generate_binary_structure(2, 1)
    M_cam = binary_opening(M_cam, st, iterations=1)
    M_cam = binary_closing(M_cam, st, iterations=2)
    M_cam = binary_erosion(M_cam, iterations=2)

    # keep largest connected component only
    lab, nlab = label(M_cam)
    if nlab == 0:
        raise RuntimeError("Camera ROI empty. Check lens off, SLM2 uniform, polarization, exposure.")
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = np.argmax(sizes)
    M_cam = (lab == keep)

    # --- NEW: smooth ROI into a circle ---
    M_uint8 = (M_cam.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(M_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cnts) > 0:
        cnt = max(cnts, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(cnt)
        center = (int(x), int(y))
        radius = int(radius)

        M_cam = np.zeros_like(M_cam, dtype=bool)
        yy, xx = np.ogrid[:M_cam.shape[0], :M_cam.shape[1]]
        circle_mask = (xx - center[0])**2 + (yy - center[1])**2 <= radius**2
        M_cam[circle_mask] = True

    return M_cam, D, I_low, I_high

# ------------------------------------------------------------
# Visualization helpers (saved to disk)
# ------------------------------------------------------------
def save_previews(D, M_cam, out_prefix="roi"):
    Dn = D.copy()
    if Dn.max() > Dn.min():
        Dn = (Dn - Dn.min()) / (Dn.max() - Dn.min())
    D8 = np.clip(Dn * 255, 0, 255).astype(np.uint8)

    cv2.imwrite(f"{out_prefix}_diff_preview.png", D8)

    # overlay ROI edge
    edges = cv2.Canny(D8, 50, 150)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)
    overlay = cv2.cvtColor(D8, cv2.COLOR_GRAY2BGR)
    overlay[edges > 0] = (0, 0, 255)

    M_uint8 = (M_cam.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(M_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 255, 0), 1)
    cv2.imwrite(f"{out_prefix}_roi_overlay.png", overlay)

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    win = make_slm_window("SLM")
    M_slm = build_slm1_mask()

    cam = open_camera(CAMERA_SERIAL, EXPOSURE_S)
    try:
        show_pattern_uint10(win, frame_with_slm1_grey(M_slm, G_BLACK))
        flush_frames(cam, 2)
        time.sleep(SETTLE_S)

        M_cam, D, I_low, I_high = build_camera_roi(win, M_slm, cam)

        np.save("roi_cam.npy", M_cam)
        save_previews(D, M_cam, out_prefix="roi")

        area_frac = float(M_cam.mean())
        I_low_sum  = float(np.sum(I_low[M_cam]))
        I_high_sum = float(np.sum(I_high[M_cam]))
        Imin = min(I_low_sum, I_high_sum)
        Imax = max(I_low_sum, I_high_sum)
        print(f"ROI saved to roi_cam.npy")
        print(f"Preview images: roi_diff_preview.png, roi_roi_overlay.png")
        print(f"ROI area fraction: {area_frac:.3f}")
        print(f"Sum inside ROI (low, high): {I_low_sum:.3e}, {I_high_sum:.3e}")
        print(f"Endpoint contrast: {(Imax - Imin) / max(Imax, 1.0):.3f}")

        show_pattern_uint10(win, frame_with_slm1_grey(M_slm, G_BLACK))
        time.sleep(0.5)

    finally:
        close_camera(cam)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
