#!/usr/bin/env python3
import time, numpy as np
from pylablib.devices import Thorlabs
from slm import SLM
from scipy.ndimage import binary_erosion

# ---------- user settings ----------
SLM_W, SLM_H = 1920, 1200
DISPLAY_NO   = 2
DLL_PATH     = r"dll\x64\SLMFunc.dll"
CAM_SERIAL   = "21828"

# SLM1 region (CSV with header row and left index col)
SLM1_CSV_PATH  = r"Generated SLM Patterns\SLM1.csv"
SLM1_CSV_VALUE = 1022
ATOL_FOR_CSV   = 1
EDGE_ERODE     = 1

ROI_PATH       = "roi_cam.npy"

G_BLACK = 684          # outside SLM1 region
G_LOW   = 684          # "dark" inside ROI (can be the darker of the two)
G_HIGH  = 1022         # "bright" inside ROI (may end up darker—handled below)

# Sweep list (milliseconds). Use realistic values for your camera.
EXPOSURES_MS   = [0.1, 0.5, 1, 2, 5, 8, 10, 12, 15, 20, 30, 40, 50]
N_AVG          = 6
SETTLE_S       = 0.02
TARGET_FS_FRAC = 0.85    # aim for ~85% of full scale at bright
MAX_NEARCLIP   = 0.005   # <0.5% pixels at ≥98% FS

# ---------- helpers ----------
def load_slm1_mask(csv_path):
    arr = np.genfromtxt(csv_path, delimiter=",", skip_header=1,
                        usecols=range(1, SLM_W+1), max_rows=SLM_H)
    M = np.isclose(arr, SLM1_CSV_VALUE, atol=ATOL_FOR_CSV)
    if EDGE_ERODE > 0:
        M = binary_erosion(M, iterations=EDGE_ERODE)
    if not M.any():
        raise RuntimeError("Empty SLM1 mask")
    return M

def frame_slm1_grey(M_slm, grey_code, g_black=G_BLACK):
    g = np.full((SLM_H, SLM_W), g_black, dtype=np.uint16)
    g[M_slm] = np.uint16(grey_code)
    return g

def flush_frames(cam, n=2):
    for _ in range(n):
        cam.wait_for_frame()
        cam.read_oldest_image()

def grab_avg(cam, n=N_AVG, return_dtype=False):
    frames = []
    dt = None
    for _ in range(n):
        cam.wait_for_frame()
        raw = cam.read_oldest_image()
        if return_dtype and dt is None:
            dt = raw.dtype
        frames.append(raw.astype(np.float64))
    img = np.mean(frames, axis=0)
    return (img, dt) if return_dtype else img

# ---------- main ----------
def main():
    M_cam = np.load(ROI_PATH).astype(bool)
    M_slm = load_slm1_mask(SLM1_CSV_PATH)

    cam = Thorlabs.ThorlabsTLCamera(serial=CAM_SERIAL)
    slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH)
    assert slm.open(), "Failed to open SLM"

    try:
        # show safe background to start
        slm.push_uint16(frame_slm1_grey(M_slm, G_BLACK))

        # start camera at a short exposure
        cam.set_exposure(EXPOSURES_MS[0]/1000.0)
        cam.start_acquisition()
        flush_frames(cam, 3)

        # Estimate camera full-scale properly (handles 12-bit sensors)
        slm.push_uint16(frame_slm1_grey(M_slm, G_HIGH))
        flush_frames(cam, 2); time.sleep(SETTLE_S)
        sample, raw_dtype = grab_avg(cam, n=1, return_dtype=True)
        # If it clips near 4095, assume 12-bit; else assume 16-bit
        sample_max = float(sample.max())
        FS = 4095 if sample_max <= 4095 else 65535
        # If dtype is integer and exposes bit depth, you could use that instead.
        print(f"Detected camera dtype {raw_dtype}, full-scale ≈ {FS}")

        print("exp_ms | maxpix | fracFS | nearclip |   ROI_dark |  ROI_bright | contrast")
        print("-------+--------+--------+---------+------------+-------------+---------")

        best = None  # (score, exp_ms)
        for ms in EXPOSURES_MS:
            cam.set_exposure(ms/1000.0)
            time.sleep(0.01)

            # DARK/LOW frame
            slm.push_uint16(frame_slm1_grey(M_slm, G_LOW))
            flush_frames(cam, 2); time.sleep(SETTLE_S)
            I_low = grab_avg(cam, N_AVG)

            # BRIGHT/HIGH frame
            slm.push_uint16(frame_slm1_grey(M_slm, G_HIGH))
            flush_frames(cam, 2); time.sleep(SETTLE_S)
            I_high = grab_avg(cam, N_AVG)

            # Metrics (do not assume which one is actually brighter)
            maxpix = float(I_high.max())
            fracFS = maxpix / FS
            nearclip = float(np.mean(I_high >= 0.98*FS))

            sum_low  = float(np.sum(I_low[M_cam]))
            sum_high = float(np.sum(I_high[M_cam]))
            I_bright = max(sum_low, sum_high)
            I_dark   = min(sum_low, sum_high)
            contrast = (I_bright - I_dark) / max(I_bright, 1.0)

            print(f"{ms:6.1f} | {maxpix:6.0f} | {fracFS:6.2f} | {nearclip:7.4f} | "
                  f"{I_dark:10.3e} | {I_bright:11.3e} | {contrast:7.3f}")

            # Score: prefer fracFS near target, penalize clipping, reward contrast
            clip_pen = 100.0 if nearclip > MAX_NEARCLIP else 0.0
            score = -abs(fracFS - TARGET_FS_FRAC)*10.0 - clip_pen + contrast*2.0
            if (best is None) or (score > best[0]):
                best = (score, ms)

        print(f"\nRecommended exposure ≈ {best[1]} ms "
              f"(target ~{int(TARGET_FS_FRAC*100)}% of FS={FS}, low clipping, high contrast)")

    finally:
        try: cam.stop_acquisition()
        except: pass
        try: cam.close()
        except: pass
        try: slm.close()
        except: pass

if __name__ == "__main__":
    main()
