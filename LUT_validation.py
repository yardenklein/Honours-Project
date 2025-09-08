import numpy as np
from scipy.interpolate import PchipInterpolator
from pylablib.devices import Thorlabs
from scipy.ndimage import binary_erosion
from slm import *

# ----------------- setup -----------------
W, H = 1920, 1200
DISPLAY_NO = 2
DLL_PATH   = r"dll\x64\SLMFunc.dll"
N_AVG = 5                # average a few frames for each measurement
DARK_LEVEL = 0.0         # set to your measured dark offset if you want subtraction

cam = Thorlabs.ThorlabsTLCamera(serial='21828')
cam.set_exposure(5e-3)
slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH)

# --- mask (True inside footprint) ---
# A = np.loadtxt(r"Generated SLM Patterns\SLM1.csv", delimiter=",", skiprows=1)
# M = (A == 682)

A = np.loadtxt(r"Generated SLM Patterns\SLM1.csv", delimiter=",", skiprows=1)

# mask: pixels that belong to the SLM1 “682” region, with tolerance
M0 = np.isclose(A, 1022, atol=1)        # tolerate CSV/rounding
# shrink edges by a few pixels to avoid seam/rim effects
M  = binary_erosion(M0, iterations=3)

assert M.any() and not M.all(), "Mask failed – check SLM1.csv or tolerance."


# --- load LUT and helpers ---
phi_grid, g_of_phi = np.loadtxt(r"LUT_phase_to_grey.csv", delimiter=",", skiprows=1).T
# interp_g = PchipInterpolator(phi_grid, g_of_phi, extrapolate=False)
# def phi_to_g(phi): return np.clip(interp_g(phi), 0, 1023)

phi_lo, phi_hi = float(phi_grid[0]), float(phi_grid[-1])
interp_g = PchipInterpolator(phi_grid, g_of_phi, extrapolate=False)

def phi_to_g(phi):
    phi = np.clip(phi, phi_lo, phi_hi)
    return np.clip(interp_g(phi), 0, 1023)

g_black = float(phi_to_g(0.0))
g_white = float(phi_to_g(np.pi))

print(g_black)
print(g_white)

def frame_all(phi):
    g = np.full(M.shape, g_black, float)
    g[M] = phi_to_g(phi)
    return g

def to_uint16(g):
    # if your SLM expects 10-bit, this is still fine; many drivers read low 10 bits
    return g.astype(np.uint16)

def flush_frames(n=2):
    for _ in range(n):
        cam.wait_for_frame()
        cam.read_oldest_image()

def grab_sum(n_avg=N_AVG):
    s = 0.0
    for _ in range(n_avg):
        cam.wait_for_frame()
        img = cam.read_oldest_image().astype(np.float64)
        s += np.sum(img)
    return s / n_avg - DARK_LEVEL

# ----------------- run -----------------
assert slm.open(), "Failed to open SLM"
cam.start_acquisition()

# 1) Measure Ĩmin and Ĩmax (everything inside mask at φ=0 and φ=π)
slm.push_uint16(to_uint16(frame_all(0.0)))
flush_frames(2)
Imin_hat = grab_sum()

slm.push_uint16(to_uint16(frame_all(np.pi)))
flush_frames(2)
Imax_hat = grab_sum()

print(f"Imin_hat={Imin_hat:.3e}, Imax_hat={Imax_hat:.3e}")

# 2) Ramp test using 11 target levels in [0,1]
levels = np.linspace(0.02, 0.98, 13)
meas = []

for y in levels:
    # encode y -> φ -> grey (inside mask), keep outside black
    phi = 2.0 * np.arcsin(np.sqrt(np.clip(y, 0, 1)))
    g = np.full(M.shape, g_black, float)
    g[M] = phi_to_g(phi)
    slm.push_uint16(to_uint16(g))
    flush_frames(2)
    I = grab_sum()
    meas.append(I)

cam.stop_acquisition()
cam.close()
slm.close()

meas = np.array(meas)

# 3) Normalize measurements with Ĩmin/Ĩmax and score linearity
y_meas = np.clip((meas - Imin_hat) / (Imax_hat - Imin_hat), 0, 1)

A_mat = np.vstack([levels, np.ones_like(levels)]).T
slope, offset = np.linalg.lstsq(A_mat, y_meas, rcond=None)[0]
r2 = 1 - np.sum((y_meas-levels)**2)/np.sum((levels-levels.mean())**2)
rms = np.sqrt(np.mean((y_meas-levels)**2))
print(f"slope≈{slope:.03f}, offset≈{offset:.03f}, R²≈{r2:.03f}, RMS≈{rms:.03f}")
