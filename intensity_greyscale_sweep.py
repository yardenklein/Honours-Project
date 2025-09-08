#!/usr/bin/env python3
import time
import csv
import numpy as np
import matplotlib.pyplot as plt
from pylablib.devices import Thorlabs
from slm import SLM
from scipy.ndimage import binary_erosion

# ---------- user settings ----------
SLM_W, SLM_H = 1920, 1200
DISPLAY_NO   = 2
DLL_PATH     = r"dll\x64\SLMFunc.dll"
CAM_SERIAL   = "21828"
EXPOSURE_S   = 0.05e-3
N_AVG        = 15           # frames to average per grey
SETTLE_S     = 0.02        # wait after pushing a pattern
G_BLACK      = 684         # grey outside SLM1 region
SWEEP_MIN    = 0           # inclusive
SWEEP_MAX    = 1023        # inclusive
SWEEP_STEP   = 1           # 1 = full; 2/4 faster

ROI_PATH       = "roi_cam.npy"  # from ROI finder
SLM1_CSV_PATH  = r"Generated SLM Patterns\SLM1.csv"
SLM1_CSV_VALUE = 1022
ATOL_FOR_CSV   = 1
EDGE_ERODE     = 1         # trim SLM1 edge a bit

USE_DARK_MAP   = False     # set True if you can block the beam
DARK_AVG_FRAMES= 16

# ---------- helpers ----------
def load_camera_roi(path):
    M_cam = np.load(path)
    return M_cam.astype(bool)

def load_slm1_mask(csv_path):
    # your CSV has a header row and a leftmost index column
    arr = np.genfromtxt(csv_path, delimiter=",",
                        skip_header=1, usecols=range(1, SLM_W+1),
                        max_rows=SLM_H)
    if arr.shape != (SLM_H, SLM_W):
        raise RuntimeError(f"SLM1 CSV shape {arr.shape} != {(SLM_H, SLM_W)}")
    M = np.isclose(arr, SLM1_CSV_VALUE, atol=ATOL_FOR_CSV)
    if EDGE_ERODE > 0:
        M = binary_erosion(M, iterations=EDGE_ERODE)
    if not M.any():
        raise RuntimeError("Empty SLM1 mask—check CSV/value.")
    return M

def frame_slm1_grey(M_slm, grey_code, g_black=G_BLACK):
    g = np.full((SLM_H, SLM_W), g_black, dtype=np.uint16)
    g[M_slm] = np.uint16(grey_code)
    return g

def flush_frames(cam, n=2):
    for _ in range(n):
        cam.wait_for_frame()
        cam.read_oldest_image()

def grab_avg_image(cam, n_avg):
    frames = []
    for _ in range(n_avg):
        cam.wait_for_frame()
        frames.append(cam.read_oldest_image().astype(np.float64))
    return np.mean(frames, axis=0)

# ---------- main sweep ----------
def main():
    # load masks
    M_cam = load_camera_roi(ROI_PATH)
    M_slm = load_slm1_mask(SLM1_CSV_PATH)
    print(f"ROI area fraction: {M_cam.mean():.3f}")
    print(f"SLM1 mask area fraction: {M_slm.mean():.3f}")

    # open devices
    cam = Thorlabs.ThorlabsTLCamera(serial=CAM_SERIAL)
    cam.set_exposure(EXPOSURE_S)
    cam.start_acquisition()

    slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH)
    assert slm.open(), "Failed to open SLM"

    # optional pixelwise dark map
    dark_map = 0.0
    if USE_DARK_MAP:
        print("Capturing dark map… block the beam.")
        time.sleep(0.5)
        flush_frames(cam, 3)
        dark_map = grab_avg_image(cam, DARK_AVG_FRAMES)
        print("Dark map captured.")

    try:
        # put safe background first
        slm.push_uint16(frame_slm1_grey(M_slm, G_BLACK))
        flush_frames(cam, 3)
        time.sleep(SETTLE_S)

        greys = []
        intens = []

        for val in range(SWEEP_MIN, SWEEP_MAX+1, SWEEP_STEP):
            # show pattern
            slm.push_uint16(frame_slm1_grey(M_slm, val))
            flush_frames(cam, 2)
            time.sleep(SETTLE_S)

            # measure inside ROI
            img = grab_avg_image(cam, N_AVG) - dark_map
            I = float(np.sum(img[M_cam]))
            greys.append(val)
            intens.append(I)

            if val % 64 == 0:
                vmax = img.max()
                print(f"gs={val:4d}  I={I:.3e}  maxpix={vmax:.1f}")

        # save CSV
        out_csv = "intensity_vs_greyscale.csv"
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Grey Scale", "Intensity_ROI"])
            w.writerows(zip(greys, intens))
        print(f"Saved {out_csv}")

        # quick plot
        plt.figure()
        plt.plot(greys, intens, lw=1)
        plt.xlabel("Grey Scale (10-bit)")
        plt.ylabel("Sum inside ROI")
        plt.title("SLM1: Grey → Intensity (camera ROI)")
        plt.tight_layout()
        plt.show()

    finally:
        # clean up
        try: cam.stop_acquisition()
        except: pass
        try: cam.close()
        except: pass
        try: slm.close()
        except: pass

if __name__ == "__main__":
    main()
