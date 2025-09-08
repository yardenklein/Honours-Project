#!/usr/bin/env python3
"""
Single-layer optical classifier on MNIST (subset of digits)

- SLM1 encodes input digit on LEFT circle (Amplitude control)
- SLM2 encodes class weights on RIGHT circle (Phase control)
- SLM regions = 1022 in combined CSV; background = 684
- Camera ROIs placed in diamond pattern around DC
"""

import os, time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pylablib.devices import Thorlabs
from skimage.feature import peak_local_max
from slm import SLM
from tensorflow.keras.datasets import mnist

# ---------------- user settings ----------------
COMBINED_CSV = r"Generated SLM Patterns\SLM1_SLM2_combined.csv"
BLAZED_CSV   = r"Generated SLM Patterns\SLM1_SLM2_with_blazed.csv"
DLL_PATH     = r"dll\\x64\\SLMFunc.dll"

CAMERA_SERIAL = "21828"
EXPOSURE_S    = 1.5e-3
DISPLAY_NO    = 2

DIGITS      = [0, 1, 2, 3]
N_CLASSES   = len(DIGITS)
IMG_SIZE    = 28
N_FEATURES  = IMG_SIZE * IMG_SIZE

# ~12 hours @ ~1 s/episode ≈ 43,200 episodes total
N_SAMPLES = 1500   # episodes per epoch
N_EPOCHS  = 29     # 1,500 × 29 = 43,500 episodes ≈ 12.1 hours

# evaluation + training
N_TEST    = 600
LR        = 0.005
PAD_FRAC  = 0.8
LOG_FILE  = "train_log_long.txt"
ROI_FILE  = "auto_rois.txt"

# DARK / baseline maintenance
DARK_AVG_FRAMES = 15
BASELINE_RECALC_EVERY = 5   # epochs; set 0 to disable
SEM_TARGET = 0.015          # relative SEM early stop in grab_sum
MAX_AVG_FRAMES = 15         # cap per measurement

# reproducibility
SEED = 0
np.random.seed(SEED)

# Global dark reference
DARK = None
# ------------------------------------------------

def load_mask(csv_path):
    arr = np.genfromtxt(csv_path, delimiter=",", skip_header=1, usecols=range(1,1921))
    return arr.astype(np.int32)

def flush_frames(cam, n=2):
    for _ in range(n):
        cam.wait_for_frame()
        cam.read_oldest_image()

def grab_avg_frame(cam, n_avg=5):
    acc = None
    for _ in range(n_avg):
        cam.wait_for_frame()
        img = np.array(cam.read_oldest_image(), dtype=np.float64)
        acc = img if acc is None else (acc + img)
    return acc / max(n_avg, 1)

def capture_dark(cam, n_avg=DARK_AVG_FRAMES):
    flush_frames(cam, 4)
    return grab_avg_frame(cam, n_avg=n_avg)

def grab_sum(cam, roi_mask, n_avg=MAX_AVG_FRAMES, sem_target=SEM_TARGET):
    """Average ROI sum with DARK subtraction and early-stop SEM."""
    sums = []
    for i in range(n_avg):
        cam.wait_for_frame()
        img = np.array(cam.read_oldest_image(), dtype=np.float64)
        if DARK is not None:
            img = img - DARK
            img[img < 0] = 0.0
        s = float(np.sum(img[roi_mask]))
        sums.append(s)
        if i >= 4:
            arr = np.array(sums, dtype=np.float64)
            mean = arr.mean()
            if mean > 0:
                rel_sem = (arr.std(ddof=1) / np.sqrt(len(arr))) / mean
                if rel_sem < sem_target:
                    break
    return np.mean(sums)

# --- ROI finding (diamond) ---
def _project_inside_circle(cy, cx, y, x, radius, margin):
    dy = y - cy; dx = x - cx
    r = np.hypot(dy, dx)
    max_r = max(radius - margin, 0)
    if r <= max_r or r == 0:
        return int(y), int(x)
    scale = max_r / r
    return int(round(cy + dy * scale)), int(round(cx + dx * scale))

def find_quadrant_rois(img, box_size=120, dc_exclude_radius=150, min_dc_distance=20, shift=30):
    """Diamond ROIs around DC, with uniform radial shift."""
    H, W = img.shape
    cy, cx = np.unravel_index(np.argmax(img), img.shape)
    print(f"DC at (y={cy}, x={cx})")

    yy, xx = np.ogrid[:H, :W]
    r2 = (yy - cy)**2 + (xx - cx)**2
    annulus = r2 >= dc_exclude_radius**2
    peaks = peak_local_max(img * annulus, num_peaks=40, min_distance=10, exclude_border=False)
    if len(peaks) < 2:
        sep = min(H, W) * 0.5
    else:
        sep = max(np.hypot(y2 - y1, x2 - x1) for (y1, x1) in peaks for (y2, x2) in peaks)
    allowed_radius = sep / 2.0
    roi_margin = (box_size / np.sqrt(2.0)) + 1.0
    r_min = max(dc_exclude_radius, min_dc_distance) + roi_margin + 5.0
    r_max = max(allowed_radius - roi_margin, r_min + 5.0)
    r_base = np.clip(0.6 * r_min + 0.4 * r_max, r_min, r_max)
    dirs = [(-1,0),(0,1),(1,0),(0,-1)]

    rois, masks, centers = [], [], []
    for dy, dx in dirs:
        uy, ux = float(dy), float(dx)
        r_final = np.clip(r_base - float(shift), r_min, r_max)
        y_c, x_c = cy + uy * r_final, cx + ux * r_final
        yc_i, xc_i = int(round(y_c)), int(round(x_c))
        centers.append((yc_i, xc_i))
        y0, y1 = max(yc_i - box_size//2, 0), min(yc_i + box_size//2, H)
        x0, x1 = max(xc_i - box_size//2, 0), min(xc_i + box_size//2, W)
        rois.append((y0,y1,x0,x1))
        m = np.zeros_like(img, dtype=bool); m[y0:y1,x0:x1] = True
        masks.append(m)
    return rois, masks, centers, (cy, cx, allowed_radius)

# --- encoding helpers ---
def encode_input_on_slm1(x_vec, H, W, slm1_bbox, slm1_mask):
    arr = np.full((H, W), 684, dtype=np.int32)
    img28 = x_vec.reshape((28, 28))
    y0,y1,x0,x1 = slm1_bbox; region_h, region_w = y1-y0+1, x1-x0+1
    target_h,target_w = int(region_h*PAD_FRAC), int(region_w*PAD_FRAC)
    resized = cv2.resize(img28, (target_w,target_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((region_h,region_w),dtype=np.float32)
    pad_y,pad_x=(region_h-target_h)//2,(region_w-target_w)//2
    canvas[pad_y:pad_y+target_h,pad_x:pad_x+target_w]=resized
    vals=(canvas*1022).astype(np.int32)
    submask=slm1_mask[y0:y1+1,x0:x1+1]; arr[y0:y1+1,x0:x1+1][submask]=vals[submask]
    return arr

def encode_weights_on_slm2(weights, cls_idx, H, W, slm2_bbox, slm2_mask):
    arr = np.full((H, W), 684, dtype=np.int32)
    w_img = weights[:, cls_idx].reshape((28, 28))
    y0,y1,x0,x1=slm2_bbox; region_h,region_w=y1-y0+1,x1-x0+1
    resized=cv2.resize(w_img,(region_w,region_h),interpolation=cv2.INTER_NEAREST)
    vals=(np.clip(resized,-1,1)*511+511).astype(np.int32)
    submask=slm2_mask[y0:y1+1,x0:x1+1]; arr[y0:y1+1,x0:x1+1][submask]=vals[submask]
    return arr

def main():
    global DARK

    # --- load masks ---
    combined = load_mask(COMBINED_CSV); H, W = combined.shape
    slm1_mask = (combined == 1022) & (np.arange(W)[None,:] < W//2)
    slm2_mask = (combined == 1022) & (np.arange(W)[None,:] > W//2)
    y_idx, x_idx = np.where(slm1_mask); slm1_bbox = (y_idx.min(), y_idx.max(), x_idx.min(), x_idx.max())
    y_idx, x_idx = np.where(slm2_mask); slm2_bbox = (y_idx.min(), y_idx.max(), x_idx.min(), x_idx.max())

    # --- open camera ---
    cam = Thorlabs.ThorlabsTLCamera(serial=CAMERA_SERIAL)
    cam.set_exposure(EXPOSURE_S); cam.set_image_indexing("xyb")
    cam.set_roi(1648, 2448, 1100, 1900); cam.start_acquisition(); flush_frames(cam, 4)

    # DARK reference
    DARK = capture_dark(cam, n_avg=DARK_AVG_FRAMES)

    # --- open SLM & blazed pattern for ROI discovery ---
    slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH); assert slm.open()
    blazed = load_mask(BLAZED_CSV).astype(np.uint16)
    slm.push_uint16(blazed); flush_frames(cam, 4)
    roi_frame = grab_avg_frame(cam, n_avg=6)
    rois, roi_patches, roi_centers, (DCY, DCX, ALLOWED_R) = find_quadrant_rois(roi_frame, box_size=50, shift=0)
    np.savetxt(ROI_FILE, rois, fmt="%d")

    # Save ROI figure (don’t block overnight)
    plt.figure(figsize=(8,8)); plt.imshow(roi_frame, cmap="gray")
    circ = plt.Circle((DCX, DCY), ALLOWED_R, color="cyan", fill=False, lw=2, alpha=0.8)
    plt.gca().add_patch(circ)
    for k,(y0,y1,x0,x1) in enumerate(rois):
        plt.gca().add_patch(plt.Rectangle((x0,y0), x1-x0, y1-y0, edgecolor="r", facecolor="none", lw=2))
        cyk = (y0+y1)//2; cxk = (x0+x1)//2
        plt.text(cxk, cyk, str(k), color="yellow", fontsize=12, ha="center", va="center")
    plt.title("Diamond ROIs around DC"); plt.colorbar()
    os.makedirs("figs", exist_ok=True)
    plt.savefig("figs/roi_debug.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Baseline ROI check
    def check_roi_baseline(cam, roi_patches):
        flush_frames(cam, 4); cam.wait_for_frame()
        frame = np.array(cam.read_oldest_image(), dtype=np.float64)
        if DARK is not None: frame = np.maximum(frame - DARK, 0.0)
        return np.array([np.mean(frame[m]) for m in roi_patches])
    baseline_vals = check_roi_baseline(cam, roi_patches)

    # --- init weights ---
    weights = np.random.randn(N_FEATURES, N_CLASSES)

    # --- load MNIST ---
    (x_train,y_train),(x_test,y_test)=mnist.load_data()
    train_mask=np.isin(y_train,DIGITS); test_mask=np.isin(y_test,DIGITS)
    x_train=x_train[train_mask][:N_SAMPLES].reshape((-1,N_FEATURES))/255.0
    y_train=y_train[train_mask][:N_SAMPLES]
    x_test=x_test[test_mask][:N_TEST].reshape((-1,N_FEATURES))/255.0
    y_test=y_test[test_mask][:N_TEST]
    label_map={d:i for i,d in enumerate(DIGITS)}
    y_train=np.array([label_map[y] for y in y_train]); y_test=np.array([label_map[y] for y in y_test])

    # --- logging setup ---
    open(LOG_FILE,"w").close()

    def evaluate(weights,x_data,y_data,desc="Test"):
        correct=0
        for i,(x,y_true) in enumerate(zip(x_data,y_data)):
            slm1_pattern=encode_input_on_slm1(x,H,W,slm1_bbox,slm1_mask); outputs=[]
            for c in range(N_CLASSES):
                slm2_pattern=encode_weights_on_slm2(weights,c,H,W,slm2_bbox,slm2_mask)
                combined=np.maximum(slm1_pattern,slm2_pattern)
                slm.push_uint16(combined.astype(np.uint16)); flush_frames(cam,2)
                I=grab_sum(cam,roi_patches[c]); outputs.append(I)
            outputs=np.clip(np.array(outputs)-baseline_vals,0,None)
            outputs=outputs/(np.sum(outputs)+1e-9); y_pred=np.argmax(outputs)
            if y_pred==y_true: correct+=1
        acc=correct/len(y_data)
        print(f"{desc} accuracy = {acc:.2f}")
        return acc

    try:
        # --- training ---
        for epoch in range(N_EPOCHS):
            print(f"\nEpoch {epoch+1}/{N_EPOCHS}")
            t0=time.time(); correct=0

            # shuffle training each epoch
            idx = np.random.permutation(len(x_train))
            x_train_epoch = x_train[idx]
            y_train_epoch = y_train[idx]

            verbose_epoch = (epoch < 2)  # detailed logs for first 2
            for i,(x,y_true) in enumerate(zip(x_train_epoch,y_train_epoch)):
                slm1_pattern=encode_input_on_slm1(x,H,W,slm1_bbox,slm1_mask); outputs=[]
                for c in range(N_CLASSES):
                    slm2_pattern=encode_weights_on_slm2(weights,c,H,W,slm2_bbox,slm2_mask)
                    combined=np.maximum(slm1_pattern,slm2_pattern)
                    slm.push_uint16(combined.astype(np.uint16)); flush_frames(cam,2)
                    I=grab_sum(cam,roi_patches[c]); outputs.append(I)

                outputs=np.clip(np.array(outputs)-baseline_vals,0,None)
                outputs=outputs/(np.sum(outputs)+1e-9); y_pred=np.argmax(outputs)

                if y_pred==y_true:
                    correct+=1
                else:
                    weights[:,y_true]+=LR*x
                    weights[:,y_pred]-=LR*x

                if verbose_epoch:
                    if (i+1) % 1 == 0:
                        rolling_acc = correct / (i + 1)
                        line = (f"[Epoch {epoch+1}, Step {i}] "
                                f"true={y_true}, pred={y_pred}, "
                                f"rolling_acc={rolling_acc:.3f}, "
                                f"outputs={np.round(outputs,3)}")
                        print(line)
                        with open(LOG_FILE, "a") as f:
                            f.write(line + "\n")
                else:
                    if (i+1) % 500 == 0:
                        print(f" Step {i+1}: rolling acc={correct/(i+1):.3f}")

            train_acc=correct/len(x_train_epoch)
            test_acc=evaluate(weights,x_test,y_test,"Test")
            with open(LOG_FILE,"a") as f:
                f.write(f"Epoch {epoch+1}: train acc={train_acc:.3f}, test acc={test_acc:.3f}, "
                        f"time={time.time()-t0:.1f}s\n")
            np.save(f"weights_epoch{epoch+1}.npy",weights)

            # optional drift handling
            if BASELINE_RECALC_EVERY and ((epoch+1) % BASELINE_RECALC_EVERY == 0):
                print("Re-capturing DARK and baseline...")
                DARK = capture_dark(cam, n_avg=DARK_AVG_FRAMES)
                baseline_vals[:] = check_roi_baseline(cam, roi_patches)

    finally:
        # cleanup even on interrupt/error
        try:
            cam.stop_acquisition()
        except Exception:
            pass
        try:
            cam.close()
        except Exception:
            pass
        try:
            slm.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()
