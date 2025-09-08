#!/usr/bin/env python3
"""
Single-layer optical classifier on MNIST (subset of digits)

- SLM1 (Amplitude control) encodes input digit on the LEFT circle
- SLM2 (Phase control) encodes class weights on the RIGHT circle
- SLM regions are defined by value 1022 in the combined CSV
- Background everywhere else is 684
- Camera ROI is split into discrete patches (Ozcan-style) to read per-class scores
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from pylablib.devices import Thorlabs
from skimage.feature import peak_local_max
from slm import SLM
from tensorflow.keras.datasets import mnist

# ---------------- user settings ----------------
COMBINED_CSV = r"Generated SLM Patterns\SLM1_SLM2_combined.csv"
DLL_PATH     = r"dll\\x64\\SLMFunc.dll"

CAMERA_SERIAL = "21828"
EXPOSURE_S    = 4.5e-3
DISPLAY_NO    = 2

DIGITS      = [0, 1, 2, 3]   # only classify 4 digits
N_CLASSES   = len(DIGITS)
IMG_SIZE    = 28
N_FEATURES  = IMG_SIZE * IMG_SIZE

N_EPOCHS    = 2
N_SAMPLES   = 300    # train subset
N_TEST      = 50    # test subset
LR          = 0.01
PAD_FRAC    = 0.8   # scale factor for padding inputs on SLM1
LOG_FILE    = "train_log.txt"
ROI_FILE    = "auto_rois.txt"
# ------------------------------------------------

# NEW: blazed pattern to determine DC/±1 separation
BLAZED_CSV  = r"Generated SLM Patterns\SLM1_SLM2_with_blazed.csv"

# --- helpers ---
def load_mask(csv_path):
    arr = np.genfromtxt(csv_path, delimiter=",", skip_header=1,
                        usecols=range(1,1921))
    return arr.astype(np.int32)

def flush_frames(cam, n=2):
    for _ in range(n):
        cam.wait_for_frame()
        cam.read_oldest_image()

def grab_sum(cam, roi_mask, n_avg=3):
    s = 0.0
    for _ in range(n_avg):
        cam.wait_for_frame()
        img = np.array(cam.read_oldest_image(), dtype=np.float64)
        s += np.sum(img[roi_mask])
    return s / n_avg

def grab_avg_frame(cam, n_avg=5):
    acc = None
    for _ in range(n_avg):
        cam.wait_for_frame()
        img = np.array(cam.read_oldest_image(), dtype=np.float64)
        if acc is None:
            acc = img
        else:
            acc += img
    return acc / max(n_avg, 1)

def _project_inside_circle(cy, cx, y, x, radius, margin):
    """
    Move (y,x) toward (cy,cx) if it's outside the circle of radius - margin.
    Ensures a square ROI of half-diagonal=margin stays inside the circle.
    """
    dy = y - cy
    dx = x - cx
    r = np.hypot(dy, dx)
    max_r = max(radius - margin, 0)
    if r <= max_r or r == 0:
        return int(y), int(x)
    scale = max_r / r
    y_new = cy + dy * scale
    x_new = cx + dx * scale
    return int(round(y_new)), int(round(x_new))

def find_quadrant_rois(img, box_size=120, dc_exclude_radius=100, min_dc_distance=20, shift=0):
    """Place four ROIs in a diamond around DC. Positive `shift` pulls ROIs TOWARD DC
    by `shift` pixels (radially); negative pushes them AWAY.
    The same radial delta is applied to all 4 boxes (then clipped to valid bounds)."""
    H, W = img.shape

    # --- DC location ---
    cy, cx = np.unravel_index(np.argmax(img), img.shape)
    print(f"DC at (y={cy}, x={cx})")

    # --- estimate ±1 separation (farthest peak pair outside DC core) ---
    yy, xx = np.ogrid[:H, :W]
    r2 = (yy - cy)**2 + (xx - cx)**2
    annulus = r2 >= dc_exclude_radius**2
    peaks = peak_local_max(img * annulus, num_peaks=40, min_distance=10, exclude_border=False)
    if len(peaks) < 2:
        print("Not enough peaks found; using fallback radius.")
        sep = min(H, W) * 0.5
    else:
        best_sep = -1.0
        for i in range(len(peaks)):
            for j in range(i+1, len(peaks)):
                y1, x1 = peaks[i]; y2, x2 = peaks[j]
                d = np.hypot(y2 - y1, x2 - x1)
                if d > best_sep:
                    best_sep = d
        sep = best_sep if best_sep > 0 else min(H, W) * 0.5
        print(f"Estimated ±1 separation ≈ {sep:.1f} px")

    # --- geometry limits ---
    allowed_radius = sep / 2.0
    roi_margin = (box_size / np.sqrt(2.0)) + 1.0                      # ensure the whole square fits
    inner_clear = max(dc_exclude_radius, min_dc_distance) + roi_margin + 5.0
    r_min = inner_clear
    r_max = max(allowed_radius - roi_margin, r_min + 5.0)

    # base radius we’ll use before applying the uniform shift
    r_base = np.clip(0.6 * r_min + 0.4 * r_max, r_min, r_max)

    # diamond directions: up, right, down, left
    dirs = [(-1, 0), (0, +1), (+1, 0), (0, -1)]

    rois, masks, centers = [], [], []
    for dy, dx in dirs:
        # unit direction from DC
        uy, ux = float(dy), float(dx)

        # starting center on the base radius
        y0 = cy + uy * r_base
        x0 = cx + ux * r_base

        # ----- UNIFORM RADIAL SHIFT -----
        # positive shift pulls IN toward DC; negative pushes OUT
        r_desired = r_base - float(shift)

        # clip to valid annulus [r_min, r_max] identically for all boxes
        r_final = np.clip(r_desired, r_min, r_max)

        y_c = cy + uy * r_final
        x_c = cx + ux * r_final

        yc_i, xc_i = int(round(y_c)), int(round(x_c))
        centers.append((yc_i, xc_i))

        # build square ROI about the (shifted) center
        y0b = max(yc_i - box_size // 2, 0)
        y1b = min(yc_i + box_size // 2, H)
        x0b = max(xc_i - box_size // 2, 0)
        x1b = min(xc_i + box_size // 2, W)
        rois.append((y0b, y1b, x0b, x1b))

        m = np.zeros_like(img, dtype=bool)
        m[y0b:y1b, x0b:x1b] = True
        masks.append(m)

    return rois, masks, centers, (cy, cx, allowed_radius)



# --- load combined mask ---
combined = load_mask(COMBINED_CSV)
H, W = combined.shape

slm1_mask = (combined == 1022) & (np.arange(W)[None, :] < W//2)
slm2_mask = (combined == 1022) & (np.arange(W)[None, :] > W//2)

y_idx, x_idx = np.where(slm1_mask)
slm1_bbox = (y_idx.min(), y_idx.max(), x_idx.min(), x_idx.max())
y_idx, x_idx = np.where(slm2_mask)
slm2_bbox = (y_idx.min(), y_idx.max(), x_idx.min(), x_idx.max())

# --- open camera ---
cam = Thorlabs.ThorlabsTLCamera(serial=CAMERA_SERIAL)
cam.set_exposure(EXPOSURE_S)
cam.set_image_indexing("xyb")

ROI_X0, ROI_W = 1648, 2448
ROI_Y0, ROI_H = 1100, 1900
cam.set_roi(ROI_X0, ROI_W, ROI_Y0, ROI_H)
cam.start_acquisition()
flush_frames(cam, 4)

# --- open SLM & push the blazed pattern for ROI discovery ---
slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH)
assert slm.open(), "Failed to open SLM"

blazed = load_mask(BLAZED_CSV).astype(np.uint16)
slm.push_uint16(blazed)
flush_frames(cam, 4)

# Average a few frames while the blaze is on
roi_frame = grab_avg_frame(cam, n_avg=6)

# --- automatically find ROIs from the blazed image ---
rois, roi_patches, roi_centers, (DCY, DCX, ALLOWED_R) = find_quadrant_rois(
    roi_frame, box_size=100, shift=0, dc_exclude_radius=100, min_dc_distance=20,
)
np.savetxt(ROI_FILE, rois, fmt="%d")
print(f"Saved {len(rois)} ROIs to {ROI_FILE}")
print(f"Allowed circle: center=({DCY},{DCX}), radius={ALLOWED_R:.1f}px")

# --- visualize ROIs ---
plt.figure(figsize=(8, 8))
plt.imshow(roi_frame, cmap="gray")
circ = plt.Circle((DCX, DCY), ALLOWED_R, color="cyan", fill=False, linewidth=2, alpha=0.8)
plt.gca().add_patch(circ)
for k, (y0, y1, x0, x1) in enumerate(rois):
    plt.gca().add_patch(plt.Rectangle((x0, y0), x1-x0, y1-y0,
                                      edgecolor="r", facecolor="none", linewidth=2))
    cyk = (y0 + y1) // 2; cxk = (x0 + x1) // 2
    plt.text(cxk, cyk, str(k), color="yellow", fontsize=12, ha="center", va="center")
plt.title("Diamond ROIs around DC within ±1-separation circle (from blazed pattern)")
plt.colorbar()
plt.show()

# --- baseline ROI check ---
def check_roi_baseline(cam, roi_patches, n_avg=5):
    flush_frames(cam, 4)
    cam.wait_for_frame()
    frame = np.array(cam.read_oldest_image(), dtype=np.float64)
    roi_means = [np.mean(frame[m]) for m in roi_patches]
    for k, val in enumerate(roi_means):
        print(f"ROI {k}: mean baseline intensity = {val:.2f}")
    return np.array(roi_means)

baseline_vals = check_roi_baseline(cam, roi_patches, n_avg=5)

# --- init weights ---
weights = np.random.randn(N_FEATURES, N_CLASSES)

# --- encoding ---
def encode_input_on_slm1(x_vec):
    arr = np.full((H, W), 684, dtype=np.int32)
    img28 = x_vec.reshape((28, 28))
    y0, y1, x0, x1 = slm1_bbox
    region_h, region_w = y1 - y0 + 1, x1 - x0 + 1
    target_h, target_w = int(region_h * PAD_FRAC), int(region_w * PAD_FRAC)
    resized = cv2.resize(img28, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    pad_y = (region_h - target_h) // 2
    pad_x = (region_w - target_w) // 2
    canvas = np.zeros((region_h, region_w), dtype=np.float32)
    canvas[pad_y:pad_y+target_h, pad_x:pad_x+target_w] = resized
    vals = (canvas * 1022).astype(np.int32)
    submask = slm1_mask[y0:y1+1, x0:x1+1]
    arr[y0:y1+1, x0:x1+1][submask] = vals[submask]
    return arr

def encode_weights_on_slm2(weights, cls_idx):
    arr = np.full((H, W), 684, dtype=np.int32)
    w_img = weights[:, cls_idx].reshape((28, 28))
    y0, y1, x0, x1 = slm2_bbox
    region_h, region_w = y1 - y0 + 1, x1 - x0 + 1
    resized = cv2.resize(w_img, (region_w, region_h), interpolation=cv2.INTER_NEAREST)
    vals = (np.clip(resized, -1, 1) * 511 + 511).astype(np.int32)
    submask = slm2_mask[y0:y1+1, x0:x1+1]
    arr[y0:y1+1, x0:x1+1][submask] = vals[submask]
    return arr

# --- load MNIST ---
(x_train, y_train), (x_test, y_test) = mnist.load_data()
train_mask = np.isin(y_train, DIGITS)
test_mask  = np.isin(y_test, DIGITS)

x_train = x_train[train_mask][:N_SAMPLES].reshape((-1, N_FEATURES)) / 255.0
y_train = y_train[train_mask][:N_SAMPLES]
x_test  = x_test[test_mask][:N_TEST].reshape((-1, N_FEATURES)) / 255.0
y_test  = y_test[test_mask][:N_TEST]

label_map = {d: i for i, d in enumerate(DIGITS)}
y_train = np.array([label_map[y] for y in y_train])
y_test  = np.array([label_map[y] for y in y_test])

# --- logging setup ---
open(LOG_FILE, "w").close()

def evaluate(weights, x_data, y_data, desc="Test"):
    correct = 0
    for i, (x, y_true) in enumerate(zip(x_data, y_data)):
        slm1_pattern = encode_input_on_slm1(x)
        outputs = []
        for c in range(N_CLASSES):
            slm2_pattern = encode_weights_on_slm2(weights, c)
            combined_frame = np.maximum(slm1_pattern, slm2_pattern)
            slm.push_uint16(combined_frame.astype(np.uint16))
            flush_frames(cam, 2)
            I = grab_sum(cam, roi_patches[c])
            outputs.append(I)
        outputs = np.clip(np.array(outputs) - baseline_vals, 0, None)
        outputs = outputs / (np.sum(outputs) + 1e-9)
        y_pred = np.argmax(outputs)
        if y_pred == y_true:
            correct += 1
    acc = correct / len(y_data)
    print(f"{desc} accuracy = {acc:.2f}")
    return acc

# cam.stop_acquisition()
# cam.close()

# # Re open the camera
# cam = Thorlabs.ThorlabsTLCamera(serial=CAMERA_SERIAL)
# cam.set_exposure(1.5e-3)
# cam.set_image_indexing("xyb")

# ROI_X0, ROI_W = 1648, 2448
# ROI_Y0, ROI_H = 1100, 1900
# cam.set_roi(ROI_X0, ROI_W, ROI_Y0, ROI_H)
# cam.start_acquisition()
# flush_frames(cam, 4)

# --- training ---
for epoch in range(N_EPOCHS):
    print(f"\nEpoch {epoch+1}/{N_EPOCHS}")
    correct = 0
    for i, (x, y_true) in enumerate(zip(x_train, y_train)):
        slm1_pattern = encode_input_on_slm1(x)
        outputs = []
        for c in range(N_CLASSES):
            slm2_pattern = encode_weights_on_slm2(weights, c)
            combined_frame = np.maximum(slm1_pattern, slm2_pattern)
            slm.push_uint16(combined_frame.astype(np.uint16))
            flush_frames(cam, 2)
            I = grab_sum(cam, roi_patches[c])
            outputs.append(I)

        outputs = np.clip(np.array(outputs) - baseline_vals, 0, None)
        outputs = outputs / (np.sum(outputs) + 1e-9)
        y_pred = np.argmax(outputs)

        if y_pred == y_true:
            correct += 1
        else:
            weights[:, y_true] += LR * x
            weights[:, y_pred] -= LR * x

        # --- extra logging for sanity check ---
        # if epoch == 0:  # only print during the first epoch
        #     if i < 300:  # show first 300 samples
        rolling_acc = correct / (i + 1)
        print(f"[Epoch {epoch+1}, Step {i}] "
                f"true={y_true}, pred={y_pred}, "
                f"rolling_acc={rolling_acc:.3f}, "
                f"outputs={np.round(outputs,3)}")

    train_acc = correct / len(x_train)
    test_acc = evaluate(weights, x_test, y_test, desc="Test")

    with open(LOG_FILE, "a") as f:
        f.write(f"Epoch {epoch+1}: train acc={train_acc:.3f}, test acc={test_acc:.3f}\n")
        f.flush()
    np.save(f"weights_epoch{epoch+1}.npy", weights)

# --- cleanup ---
cam.stop_acquisition()
cam.close()
slm.close()
