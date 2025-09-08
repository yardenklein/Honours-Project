import numpy as np
import matplotlib.pyplot as plt
import time
from pylablib.devices import Thorlabs
from slm import SLM
from scipy.optimize import curve_fit

# --- user settings ---
BINARY_CSV      = r"Generated SLM Patterns\SLM1_SLM2_grating.csv"   # pre-made grating
CALIBRATION_OUT = r"Generated SLM Patterns\phase_calibration.csv"
COMBINED_CSV    = r"Generated SLM Patterns\SLM1_SLM2_combined.csv"  # regions: BG=682, SLM1=1000, SLM2=1022

DLL_PATH      = r"dll\\x64\\SLMFunc.dll"
DISPLAY_NO    = 2
CAMERA_SERIAL = "21828"
EXPOSURE_S    = 1.5e-3

GREY_SWEEP    = range(0, 1024, 10)   # sweep in steps of 10
N_AVG_FRAMES  = 10
ROI_RADIUS    = 40   # radius for circular ROI

ROI_X0, ROI_W = 2148, 2408
ROI_Y0, ROI_H = 1420, 1536

SLM_W, SLM_H = 1920, 1200

SLM1_GREY = 1022   # fixed grey value for SLM1 region

# Tags in COMBINED_CSV
BG_TAG   = 682
SLM1_TAG = 1000
SLM2_TAG = 1022

# --- timing guards ---
SLM_SETTLE_S   = 0.5     # wait after pushing a new SLM pattern (LC + driver latency)  <-- increased
FLUSH_MARGIN_S = 0.02    # extra margin before grabbing
DOUBLE_PUSH    = True    # push the same frame twice to guarantee a flip
USE_BARRIER    = True    # optional: push a plain background barrier frame before target  <-- enabled

# --- helpers ---
def load_csv_mask(csv_path):
    arr = np.genfromtxt(csv_path, delimiter=",", filling_values=0)
    print("Loaded raw CSV shape:", arr.shape, "dtype:", arr.dtype)
    print("Min/Max greys:", arr.min(), arr.max())
    if arr.shape == (SLM_H+1, SLM_W+1):
        arr = arr[1:, 1:]
        print("Dropped first row/col ->", arr.shape)
    if arr.shape != (SLM_H, SLM_W):
        raise RuntimeError(f"Unexpected CSV shape {arr.shape}, expected {(SLM_H, SLM_W)}")
    return arr.astype(np.uint16)

def save_csv_with_labels(path, arr):
    """Save array with row/col labels and 'Y/X' in top-left corner."""
    H, W = arr.shape
    out = np.zeros((H+1, W+1), dtype=object)
    out[0, 0] = "Y/X"
    out[0, 1:] = np.arange(W)
    out[1:, 0] = np.arange(H)
    out[1:, 1:] = arr
    np.savetxt(path, out, fmt="%s", delimiter=",")

def flush_frames(cam, n=2):
    for _ in range(n):
        cam.wait_for_frame()
        cam.read_oldest_image()

def grab_avg_image(cam, n_avg=5):
    frames = []
    for _ in range(n_avg):
        cam.wait_for_frame()
        frames.append(np.array(cam.read_oldest_image(), dtype=np.float64))
    return np.mean(frames, axis=0)

def make_circular_mask(shape, center, radius):
    Y, X = np.ogrid[:shape[0], :shape[1]]
    dist = (X - center[0])**2 + (Y - center[1])**2
    return dist <= radius**2

# 2D Gaussian for fitting
def twoD_gaussian(coords, amplitude, xo, yo, sigma_x, sigma_y, theta, offset):
    x, y = coords
    xo = float(xo); yo = float(yo)
    a = (np.cos(theta)**2)/(2*sigma_x**2) + (np.sin(theta)**2)/(2*sigma_y**2)
    b = -(np.sin(2*theta))/(4*sigma_x**2) + (np.sin(2*theta))/(4*sigma_y**2)
    c = (np.sin(theta)**2)/(2*sigma_x**2) + (np.cos(theta)**2)/(2*sigma_y**2)
    g = offset + amplitude*np.exp(-(a*((x-xo)**2) + 2*b*(x-xo)*(y-yo) + c*((y-yo)**2)))
    return g.ravel()

def find_diffraction_roi(img, radius=30):
    """Fit a 2D Gaussian to find spot center and return a circular ROI mask."""
    y = np.arange(img.shape[0]); x = np.arange(img.shape[1])
    x, y = np.meshgrid(x, y)
    initial_guess = (img.max(), img.shape[1]//2, img.shape[0]//2, 10, 10, 0, np.median(img))
    try:
        popt, _ = curve_fit(twoD_gaussian, (x, y), img.ravel(), p0=initial_guess)
        cx, cy = int(popt[1]), int(popt[2])
    except RuntimeError:
        print("Gaussian fit failed, falling back to centroid.")
        Y, X = np.indices(img.shape); total = img.sum()
        cx = int((X * img).sum() / total); cy = int((Y * img).sum() / total)
    center = (cx, cy)
    mask = make_circular_mask(img.shape, center, radius)
    # Debug plot
    plt.figure()
    plt.imshow(img, cmap="gray")
    circ = plt.Circle(center, radius, color="r", fill=False, lw=2)
    plt.gca().add_patch(circ)
    plt.title(f"ROI centered at Gaussian fit {center}")
    plt.savefig("roi_debug.png", dpi=150)
    plt.show()
    print(f"ROI center={center}, radius={radius}")
    return mask

def frames_to_flush(exposure_s, settle_s, margin_s, n_avg=N_AVG_FRAMES):
    # ensure we discard all pre-update frames + give margin for LC settling
    base = int(np.ceil((settle_s + margin_s) / max(exposure_s, 1e-6))) + 2
    return max(base, 2*n_avg + 10)

def push_frame(slm, frame):
    # Ensure dtype/contiguity for the DLL
    frame_c = np.ascontiguousarray(frame.astype(np.uint16))
    slm.push_uint16(frame_c)

def apply_and_wait(slm, cam, frame, barrier=None):
    # optional barrier frame to force a definite flip
    if USE_BARRIER and barrier is not None:
        push_frame(slm, barrier)
        time.sleep(SLM_SETTLE_S)
        flush_frames(cam, frames_to_flush(EXPOSURE_S, SLM_SETTLE_S, FLUSH_MARGIN_S))
    # push target (double-push if requested)
    push_frame(slm, frame)
    if DOUBLE_PUSH:
        time.sleep(SLM_SETTLE_S / 2)
        push_frame(slm, frame)
    # EXTRA settle before we start draining the camera FIFO
    time.sleep(SLM_SETTLE_S)
    flush_frames(cam, frames_to_flush(EXPOSURE_S, SLM_SETTLE_S, FLUSH_MARGIN_S))

# --- main ---
if __name__ == "__main__":
    # Load region map (combined) and grating map (baseline)
    regions_frame = load_csv_mask(COMBINED_CSV)
    grating_frame = load_csv_mask(BINARY_CSV)
    base_frame = regions_frame

    # Identify SLM1 region
    slm1_mask = (regions_frame == SLM1_TAG)

    # Identify full SLM2 region
    slm2_mask = (regions_frame == SLM2_TAG)

    # Hard-code stripe values inside SLM2 as 0 and 200
    stripe_const0 = slm2_mask & (grating_frame == 0)
    stripe_sweep  = slm2_mask & (grating_frame == 200)

    print("SLM1 mask pixel count:", slm1_mask.sum())
    print("SLM2 mask pixel count:", slm2_mask.sum())
    print("Stripe (const0) pixels:", stripe_const0.sum())
    print("Stripe (sweep)  pixels:", stripe_sweep.sum())

    # --- open devices ---
    slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH)
    assert slm.open(), "Failed to open SLM"

    cam = Thorlabs.ThorlabsTLCamera(serial=CAMERA_SERIAL)
    cam.set_exposure(EXPOSURE_S)
    cam.set_image_indexing("xyb")
    cam.set_roi(ROI_X0, ROI_W, ROI_Y0, ROI_H)
    cam.start_acquisition()
    flush_frames(cam, frames_to_flush(EXPOSURE_S, 0, FLUSH_MARGIN_S))

    # Barrier frame (plain background + SLM1 fixed), used only if USE_BARRIER=True
    barrier = np.full_like(base_frame, BG_TAG, dtype=np.uint16)
    barrier[slm1_mask] = SLM1_GREY

    # --- establish ROI at grey=500 ---
    frame500 = np.full_like(base_frame, BG_TAG, dtype=np.uint16)
    frame500[slm1_mask] = SLM1_GREY
    frame500[slm2_mask] = 0
    frame500[stripe_sweep] = 500
    apply_and_wait(slm, cam, frame500, barrier=barrier)

    img500 = grab_avg_image(cam, n_avg=N_AVG_FRAMES)
    ROI_MASK = find_diffraction_roi(img500, radius=ROI_RADIUS)

    # --- quick toggle sanity: 0 -> strong -> 0 ---
    for test_grey in (0, 900, 0):
        frameT = np.full_like(base_frame, BG_TAG, dtype=np.uint16)
        frameT[slm1_mask] = SLM1_GREY
        frameT[slm2_mask] = 0
        frameT[stripe_sweep] = test_grey
        apply_and_wait(slm, cam, frameT, barrier=barrier)
        imgT = grab_avg_image(cam, n_avg=N_AVG_FRAMES)
        print(f"[Toggle test] grey={test_grey}, ROI mean={np.mean(imgT[ROI_MASK]):.3f}")

    # --- run sweep ---
    intensities = []
    baseline_val = None
    for grey in GREY_SWEEP:
        frame = np.full_like(base_frame, BG_TAG, dtype=np.uint16)
        frame[slm1_mask] = SLM1_GREY
        frame[slm2_mask] = 0
        frame[stripe_sweep] = grey

        if grey == 0:
            save_csv_with_labels(r"Generated SLM Patterns/grey0_pattern.csv", frame)

        apply_and_wait(slm, cam, frame, barrier=barrier)

        img = grab_avg_image(cam, n_avg=N_AVG_FRAMES)
        I = np.mean(img[ROI_MASK])

        if grey == 0:
            baseline_val = I
            print(f"Baseline ROI intensity={baseline_val:.3f}")
            plt.figure(figsize=(3.4, 5.0))
            plt.imshow(img, cmap="gray")
            plt.title("Grey=0 camera frame (averaged)")
            plt.colorbar()
            plt.savefig("grey0_frame.png", dpi=150)
            plt.show()

        I_corr = I - baseline_val
        intensities.append(I_corr)
        print(f"Grey {grey}: raw={I:.3f}, corrected={I_corr:.3f}")

    intensities = np.array(intensities)
    norm_I = (intensities - intensities.min()) / (intensities.max() - intensities.min())

    np.savetxt(
        CALIBRATION_OUT,
        np.c_[list(GREY_SWEEP), intensities, norm_I],
        delimiter=",",
        header="grey_level,raw_intensity,normalised_intensity",
        comments=""
    )
    print(f"Saved phase calibration sweep to {CALIBRATION_OUT}")

    cam.stop_acquisition()
    cam.close()
    slm.close()

    # --- plot calibration curve ---
    plt.figure(figsize=(10, 6))
    plt.plot(list(GREY_SWEEP), norm_I, "s-", label="Normalised (0–1)")
    plt.xlabel("SLM Grey Level")
    plt.ylabel("Diffraction Intensity (a.u.)")
    plt.title("Phase Calibration Curve (+1 order ROI)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
