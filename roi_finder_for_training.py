#!/usr/bin/env python3
"""
ROI Finder Script

- Opens Thorlabs camera
- Captures a few averaged frames
- Detects the DC (brightest spot) and masks it
- Finds the 4 strongest diffraction peaks
- Defines ROIs around them
- Saves ROI centers to rois.txt
- Plots and shows them on the averaged frame
"""

import numpy as np
import matplotlib.pyplot as plt
from pylablib.devices import Thorlabs
from skimage.feature import peak_local_max

# ---------------- user settings ----------------
CAMERA_SERIAL = "21828"
EXPOSURE_S    = 0.4e-3
ROI_X0, ROI_W = 1548, 2548
ROI_Y0, ROI_H = 1000, 2000
N_AVG         = 5       # average this many frames
ROI_SIZE      = 160     # size of square ROIs
EXCLUDE_R     = 120     # radius to exclude around DC
OUT_FILE      = "rois.txt"
# ------------------------------------------------

def grab_avg_frame(cam, n_avg=5):
    """Grab and average n_avg frames."""
    img = None
    for _ in range(n_avg):
        cam.wait_for_frame()
        frame = np.array(cam.read_oldest_image(), dtype=np.float64)
        img = frame if img is None else img + frame
    return img / n_avg

def find_rois(img, roi_size=160, exclude_radius=100):
    """Find 4 ROIs at brightest peaks excluding DC."""
    H, W = img.shape
    cy, cx = np.unravel_index(np.argmax(img), img.shape)
    print(f"DC located at (y={cy}, x={cx})")

    yy, xx = np.ogrid[:H, :W]
    dc_mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= exclude_radius**2
    masked = img.copy()
    masked[dc_mask] = 0.0

    coords = peak_local_max(masked, num_peaks=4, min_distance=roi_size//2)
    print("Found ROI centers:", coords)

    roi_centers = [(int(y), int(x)) for (y, x) in coords]

    roi_masks = []
    for (y_c, x_c) in roi_centers:
        mask = np.zeros((H, W), dtype=bool)
        y0 = max(y_c - roi_size//2, 0)
        y1 = min(y_c + roi_size//2, H)
        x0 = max(x_c - roi_size//2, 0)
        x1 = min(x_c + roi_size//2, W)
        mask[y0:y1, x0:x1] = True
        roi_masks.append(mask)

    return roi_masks, roi_centers

def save_rois(roi_centers, out_file):
    """Save ROI centers to text file."""
    with open(out_file, "w") as f:
        for i, (y, x) in enumerate(roi_centers):
            f.write(f"ROI {i}: y={y}, x={x}\n")
    print(f"Saved ROI centers to {out_file}")

def plot_rois(img, roi_centers, roi_size=160):
    """Plot ROI squares on top of image."""
    plt.figure(figsize=(8, 8))
    plt.imshow(img, cmap="gray")
    for k, (y_c, x_c) in enumerate(roi_centers):
        rect = plt.Rectangle((x_c - roi_size//2, y_c - roi_size//2),
                             roi_size, roi_size,
                             edgecolor="r", facecolor="none", linewidth=2)
        plt.gca().add_patch(rect)
        plt.text(x_c, y_c, f"{k}", color="yellow", ha="center", va="center")
    plt.title("Automatically found ROIs")
    plt.colorbar()
    plt.show()

# ---------------- main ----------------
if __name__ == "__main__":
    cam = Thorlabs.ThorlabsTLCamera(serial=CAMERA_SERIAL)
    cam.set_exposure(EXPOSURE_S)
    cam.set_image_indexing("xyb")
    cam.set_roi(ROI_X0, ROI_W, ROI_Y0, ROI_H)
    cam.start_acquisition()

    # flush frames
    for _ in range(4):
        cam.wait_for_frame()
        cam.read_oldest_image()

    img = grab_avg_frame(cam, N_AVG)
    roi_masks, roi_centers = find_rois(img, roi_size=ROI_SIZE, exclude_radius=EXCLUDE_R)

    save_rois(roi_centers, OUT_FILE)
    plot_rois(img, roi_centers, roi_size=ROI_SIZE)

    cam.stop_acquisition()
    cam.close()
