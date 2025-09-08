#!/usr/bin/env python3
"""
Full SLM LUT build + hardware validation pipeline

Steps:
1. Load raw sweep CSV (greyscale vs intensity)
2. Optionally subtract dark offset
3. Extract monotonic branch (min → significant max)
4. Normalise, smooth, enforce monotonicity
5. Build LUT: phase → greyscale
6. Save LUT to CSV
7. Validate: push test amplitudes to SLM, measure inside ROI, compare vs ideal
"""

import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_erosion
from pylablib.devices import Thorlabs
from slm import SLM

# ----------------- user settings -----------------
SWEEP_CSV   = r"Generated SLM Patterns\intensity_vs_greyscale.csv"
USE_DARK_SUBTRACTION = False
DARK_LEVEL  = 6.5e7
DROP_FIRST  = 10
LUT_OUT     = "LUT_phase_to_grey.csv"

ROI_PATH    = "roi_cam.npy"             # ROI mask for camera readout
SLM1_CSV    = r"Generated SLM Patterns\SLM1_maybe.csv"  # SLM mask
SLM1_VALUE  = 1022
ATOL_FOR_CSV= 1
EDGE_ERODE  = 1

CAM_SERIAL  = "21828"
EXPOSURE_S  = 1.5e-3
N_AVG       = 30
DISPLAY_NO  = 2
DLL_PATH    = r"dll\x64\SLMFunc.dll"

# ----------------- helpers -----------------
def load_roi(path):
    return np.load(path).astype(bool)

def load_slm1_mask(csv_path, value=SLM1_VALUE, atol=ATOL_FOR_CSV):
    arr = np.genfromtxt(csv_path, delimiter=",", skip_header=1,
                        usecols=range(1, 1921), max_rows=1200)
    M = np.isclose(arr, value, atol=atol)
    if EDGE_ERODE > 0:
        M = binary_erosion(M, iterations=EDGE_ERODE)
    return M

def to_uint16(g):
    return g.astype(np.uint16)

def flush_frames(cam, n=2):
    for _ in range(n):
        cam.wait_for_frame()
        cam.read_oldest_image()

def grab_sum(cam, roi_mask, n_avg=N_AVG):
    s = 0.0
    for _ in range(n_avg):
        cam.wait_for_frame()
        img = cam.read_oldest_image().astype(np.float64)
        s += np.sum(img[roi_mask])
    return s / n_avg

# ----------------- step 1: load sweep -----------------
greyscale, intensity = [], []
with open(SWEEP_CSV, "r") as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        if len(row) < 2:
            continue
        gs = float(row[0])
        inten = float(row[1])
        if USE_DARK_SUBTRACTION:
            inten = max(inten - DARK_LEVEL, 0)
        greyscale.append(gs)
        intensity.append(inten)

gs = np.array(greyscale, dtype=float)[DROP_FIRST:]
I  = np.array(intensity,  dtype=float)[DROP_FIRST:]

# ----------------- step 2: branch extraction -----------------
plt.figure()
plt.plot(gs, I, label="Full sweep")

# global minimum
gmin_idx = int(np.argmin(I))
plt.scatter(gs[gmin_idx], I[gmin_idx], c="red", label=f"Global min @ {gs[gmin_idx]:.0f}")

# local maxima
peaks, _ = find_peaks(I, distance=20)
for p in peaks:
    plt.scatter(gs[p], I[p], c="green")
plt.xlabel("Greyscale")
plt.ylabel("Intensity")
plt.title("Sweep with extrema")
plt.legend()
plt.savefig("sweep_with_extrema.png", dpi=150)

# select branch: min → first significant peak (≥70% of global max)
peaks_after_min = [p for p in peaks if p > gmin_idx]
valid_peaks = [p for p in peaks_after_min if I[p] > 0.7 * I.max()]

if len(valid_peaks) > 0:
    gmax_idx = valid_peaks[0]
else:
    gmax_idx = len(I)-1  # fallback

gs_b = gs[gmin_idx:gmax_idx+1]
Ib   = I[gmin_idx:gmax_idx+1]

# sanity plot for branch
plt.figure()
plt.plot(gs, I, label="Full sweep")
plt.plot(gs_b, Ib, 'r-', lw=2, label="Selected branch")
plt.xlabel("Greyscale"); plt.ylabel("Intensity")
plt.title("Selected branch for LUT")
plt.legend(); plt.savefig("selected_branch.png", dpi=150)

Imin_b, Imax_b = Ib.min(), Ib.max()
contrast = (Imax_b - Imin_b) / Imax_b
print(f"Branch selected: greys {gs_b[0]:.0f} → {gs_b[-1]:.0f}")
print(f"Imin={Imin_b:.3e}, Imax={Imax_b:.3e}, contrast={contrast:.3f}")
print(f"Branch length = {len(gs_b)} points")

# ----------------- step 3: LUT build -----------------
y = (Ib - Imin_b) / (Imax_b - Imin_b)

# flip if φ=0 would map to the minimum
if y[0] < y[-1]:
    print("Mapping: φ=0 → min, φ=π → max")
else:
    print("⚠ Detected inverted branch; flipping mapping")
    y = (Imax_b - Ib) / (Imax_b - Imin_b)

win = min(51, len(y) - 1)
if win % 2 == 0: win -= 1
win = max(win, 11)
y_s = savgol_filter(y, window_length=win, polyorder=3, mode="interp")
y_mono = np.maximum.accumulate(np.clip(y_s, 0.0, 1.0))
phi = 2.0 * np.arcsin(np.sqrt(y_mono))

phi_r = np.round(phi, 12)
uniq_phi, idx = np.unique(phi_r, return_index=True)
phi_s, gs_s = phi[idx], gs_b[idx]

phi_grid = np.linspace(0.0, np.pi, 1024)
pchip = PchipInterpolator(phi_s, gs_s, extrapolate=True)
g_of_phi = np.clip(pchip(phi_grid), 0, 1023)
np.savetxt(LUT_OUT, np.c_[phi_grid, g_of_phi],
           delimiter=",", header="phi_rad,grey", comments="")

print(f"Saved LUT to {LUT_OUT}")

# ----------------- step 4: hardware validation -----------------
roi_cam = load_roi(ROI_PATH)
mask_slm = load_slm1_mask(SLM1_CSV)

cam = Thorlabs.ThorlabsTLCamera(serial=CAM_SERIAL)
cam.set_exposure(EXPOSURE_S)
cam.start_acquisition()
slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH)
assert slm.open(), "Failed to open SLM"

phi_lo, phi_hi = phi_grid[0], phi_grid[-1]
interp_g = PchipInterpolator(phi_grid, g_of_phi, extrapolate=False)

levels = np.linspace(0.05, 0.95, 15)
meas = []

try:
    for y in levels:
        phi_t = 2.0 * np.arcsin(np.sqrt(y))
        phi_t = np.clip(phi_t, phi_lo, phi_hi)
        g_val = float(np.clip(interp_g(phi_t), 0, 1023))

        g_img = np.full(mask_slm.shape, g_val, float)
        g_img[~mask_slm] = g_of_phi[0]
        slm.push_uint16(to_uint16(g_img))

        flush_frames(cam, 2)
        I = grab_sum(cam, roi_cam)
        meas.append(I)
finally:
    cam.stop_acquisition(); cam.close()
    slm.close()

meas = np.array(meas)
meas_norm = (meas - meas.min()) / (meas.max() - meas.min())

A_mat = np.vstack([levels, np.ones_like(levels)]).T
slope, offset = np.linalg.lstsq(A_mat, meas_norm, rcond=None)[0]
r2 = 1 - np.sum((meas_norm-levels)**2) / np.sum((levels-levels.mean())**2)
rms = np.sqrt(np.mean((meas_norm-levels)**2))

print("Hardware validation:")
print(f"  slope ≈ {slope:.3f}, offset ≈ {offset:.3f}")
print(f"  R² ≈ {r2:.3f}, RMS error ≈ {rms:.3f}")

plt.figure()
plt.plot(levels, levels, 'k--', label="Ideal")
plt.plot(levels, meas_norm, 'o-', label="Measured")
plt.xlabel("Target amplitude")
plt.ylabel("Measured amplitude (norm.)")
plt.title("SLM LUT Hardware Validation")
plt.legend(); plt.grid(True)
plt.savefig("lut_hardware_validation.png", dpi=150)
plt.show()
