import csv
import matplotlib.pyplot as plt

DARK = 64964023.6

greyscale = []
intensity = []

with open(r"Generated SLM Patterns\intensity_vs_greyscale_ND_1_EXP_10_with_light.csv", "r") as f:
    reader = csv.reader(f)
    next(reader)  # Skip header
    for row in reader:
        if len(row) < 2:
            continue
        gs = float(row[0])
        inten = float(row[1])
        greyscale.append(gs)
        intensity.append(max(inten-DARK,0))

# intensity = intensity[682:]
# greyscale = greyscale[682:]

# plt.plot(greyscale, intensity, label="Intensity - DARK")

# # Highlight max and min points
# max_idx = intensity.index(max(intensity))
# min_idx = intensity.index(min(intensity))

# plt.scatter(greyscale[max_idx], intensity[max_idx], color='green', label=f"Max ({greyscale[max_idx]}, {intensity[max_idx]:.2e})")
# plt.scatter(greyscale[min_idx], intensity[min_idx], color='red', label=f"Min ({greyscale[min_idx]}, {intensity[min_idx]:.2e})")

# plt.xlabel("Grey Scale")
# plt.ylabel("Intensity - DARK")
# plt.title("Intensity vs Grey Scale (with Min/Max Highlighted)")
# plt.legend()
# plt.show()

# ---- add these imports at the top ----
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import PchipInterpolator

# after you finish reading greyscale[] and intensity[] 
gs = np.array(greyscale, dtype=float)
I  = np.array(intensity,  dtype=float)

# (optional) drop first few codes to avoid the startup spike
drop_first = 12
gs = gs[drop_first:]
I  = I[drop_first:]

# pick the right-hand monotone branch (from global min to end) 
gmin_idx = int(np.argmin(I))
gs_b = gs[gmin_idx:]
Ib   = I[gmin_idx:]

# normalize on THIS branch 
Imin_b = float(Ib.min())
Imax_b = float(Ib.max())
y = (Ib - Imin_b) / (Imax_b - Imin_b)
y = np.clip(y, 0.0, 1.0)

# light smoothing + enforce monotonic increase 
# choose an odd window <= len(y); keep it modest
win = min(51, len(y) - 1)
if win % 2 == 0:
    win -= 1
win = max(win, 11)  # ensure at least 11
y_s = savgol_filter(y, window_length=win, polyorder=3, mode="interp")
y_s = np.clip(y_s, 0.0, 1.0)
# isotonic pass to guarantee non-decreasing
y_mono = np.maximum.accumulate(y_s)
eps = 1e-6
y_mono = np.clip(y_mono, eps, 1 - eps)

# intensity -> phase (radians in [0, pi])
phi = 2.0 * np.arcsin(np.sqrt(y_mono))

# make x strictly increasing for PCHIP by removing plateaus
# round to bucket near-equal values, then keep the first occurrence
phi_r = np.round(phi, 12)
uniq_phi, idx = np.unique(phi_r, return_index=True)
phi_s = phi[idx]
gs_s  = gs_b[idx]

# build LUT on a regular phase grid, with clamping at the ends
phi_grid = np.linspace(0.0, np.pi, 1024)
pchip = PchipInterpolator(phi_s, gs_s, extrapolate=True)
g_of_phi = pchip(phi_grid)
g_of_phi[phi_grid < phi_s[0]]  = gs_s[0]
g_of_phi[phi_grid > phi_s[-1]] = gs_s[-1]
g_of_phi = np.clip(g_of_phi, 0, 1023)

# save LUT 
np.savetxt(
    "LUT_phase_to_grey.csv",
    np.c_[phi_grid, g_of_phi],
    delimiter=",",
    header="phi_rad,grey",
    comments=""
)

print(f"Branch start grey (global min): g = {gs[gmin_idx]:.0f}")
print(f"Imin_branch = {Imin_b:.3e}, Imax_branch = {Imax_b:.3e}, "
      f"contrast={(Imax_b - Imin_b)/Imax_b:.3f}")

plt.figure()
plt.plot(gs_b, Ib, label="Raw branch I(g)")
plt.plot(gs_b, y_mono*(Imax_b - Imin_b) + Imin_b, '--', label="Smoothed, monotone (re-scaled)")
plt.scatter(gs_b[0], Ib[0], c='r', label="Min on branch")
plt.scatter(gs_b[-1], Ib[-1], c='g', label="Max on branch")
plt.xlabel("Grey")
plt.ylabel("Intensity (dark-subtracted)")
plt.title("Monotone branch & smoothed fit")
plt.legend()
plt.show()

# checking metrics for fitting
fitted_I = y_mono*(Imax_b - Imin_b) + Imin_b

resid = Ib - fitted_I
pct_err = 100 * resid / np.maximum(Ib, 1)   # avoid divide-by-zero near the floor
rms_pct = np.sqrt(np.mean(pct_err**2))
max_pct = np.max(np.abs(pct_err))

print(f"RMS % error: {rms_pct:.2f}%   |   Max % error: {max_pct:.2f}%")
print("Monotone check (should be True):", np.all(np.diff(fitted_I) >= 0))

