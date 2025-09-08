# import numpy as np
# import csv

# # --- user settings ---
# W, H = 1920, 1200  # Output size
# OUTPUT_CSV = r"Generated SLM Patterns\SLM1_maybe.csv"
# BG_GREY = 682      # Background grey value
# CIRCLE_GREY = 1022 # Circle grey value
# RADIUS_PX = 250   # Circle radius in pixels
# DX = -460             # Shift right (+) or left (-) in pixels
# DY = -40           # Shift down (+) or up (-) in pixels
# X_THICKNESS = 60   # Thickness of the cross lines in pixels
# # ---------------------

# def write_headered_csv(path, W, H, data):
#     header_row = [""] + [str(x) for x in range(W)]
#     y_headers = [str(y) for y in range(H)]
#     with open(path, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(header_row)
#         for y in range(H):
#             writer.writerow([y_headers[y]] + data[y, :].tolist())

# def make_circle_pattern(W, H, bg_grey, circle_grey, radius_px, dx=0, dy=0):
#     # Center of the circle (with shift)
#     cy = H // 2 + DY
#     cx = W // 2 + DX
#     yy, xx = np.ogrid[:H, :W]
#     mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
#     arr = np.full((H, W), bg_grey, dtype=np.int32)
#     arr[mask] = circle_grey
#     return arr


# def make_circle_with_X(W, H, bg_grey, circle_grey, radius_px, dx=0, dy=0, x_thickness=10, x_grey=684):
#     cy = H // 2 + DY
#     cx = W // 2 + DX
#     yy, xx = np.ogrid[:H, :W]
#     arr = np.full((H, W), bg_grey, dtype=np.int32)

#     # Circle mask
#     circle_mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
#     arr[circle_mask] = circle_grey

#     # Edge mask (make the edge of the circle max intensity)
#     edge_mask = np.abs((xx - cx) ** 2 + (yy - cy) ** 2 - radius_px ** 2) <= (8 * x_thickness * radius_px)
#     arr[edge_mask] = circle_grey

#     # Cross (X) mask (lowest greyscale value)
#     diag1 = np.abs((yy - cy) - (xx - cx)) <= x_thickness
#     diag2 = np.abs((yy - cy) + (xx - cx)) <= x_thickness
#     cross_mask = (circle_mask) & (diag1 | diag2)
#     arr[cross_mask] = x_grey  # Overwrite with lowest value

#     return arr

# def main():
#     arr = make_circle_with_X(W, H, BG_GREY, CIRCLE_GREY, RADIUS_PX, DX, DY, X_THICKNESS)
#     write_headered_csv(OUTPUT_CSV, W, H, arr)
#     print(f"Saved pattern to {OUTPUT_CSV}")

#     # Optional: visualize
#     # plt.imshow(arr, cmap='gray')
#     # plt.title("Simple Circle Pattern")
#     # plt.colorbar()
#     # plt.show()

# if __name__ == "__main__":
#     main()

# import numpy as np
# import csv

# # --- user settings ---
# W, H = 1920, 1200
# OUTPUT_CSV = r"Generated SLM Patterns\SLM2_spiral.csv"
# BG_GREY = 200          # background brightness
# CHARGE = 1               # topological charge (number of "arms")

# CENTER_X = W // 2 + 480  # base X center
# CENTER_Y = H // 2        # base Y center
# DX = -100             # shift right (+) / left (-)
# DY = -60                   # shift down (+) / up (-)
# RADIUS_PX = 400       # radius of spiral region
# # ----------------------

# def write_headered_csv(path, W, H, data):
#     header_row = [""] + [str(x) for x in range(W)]
#     y_headers = [str(y) for y in range(H)]
#     with open(path, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(header_row)
#         for y in range(H):
#             writer.writerow([y_headers[y]] + data[y, :].tolist())

# def make_spiral_phase(W, H, cx, cy, radius_px, charge=1, bg_grey=1022):
#     yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
#     arr = np.full((H, W), bg_grey, dtype=np.int32)

#     # radius mask (circle shifted by dx, dy)
#     mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2

#     # spiral phase: atan2 gives angle [-pi, pi]
#     theta = np.arctan2(yy - cy, xx - cx)
#     phi = (charge * theta) % (2 * np.pi)  # wrap 0..2pi

#     # map to greyscale
#     grey_vals = (phi / (2 * np.pi) * 700).astype(np.int32)

#     arr[mask] = grey_vals[mask]
#     return arr

# def main():
#     # apply dx, dy shifts to center
#     cx = CENTER_X + DX
#     cy = CENTER_Y + DY

#     arr = make_spiral_phase(W, H, cx, cy,
#                             RADIUS_PX, charge=CHARGE, bg_grey=BG_GREY)
#     write_headered_csv(OUTPUT_CSV, W, H, arr)
#     print(f"Saved spiral phase mask to {OUTPUT_CSV}")
#     print(f"Center=({cx},{cy}), Radius={RADIUS_PX}, Charge={CHARGE}")

# if __name__ == "__main__":
#     main()

import numpy as np
import csv

# --- user settings (SLM1: unchanged) ---
W, H = 1920, 1200  # Output size
OUTPUT_CSV = r"Generated SLM Patterns\SLM1.csv"
BG_GREY = 682      # Background grey value
CIRCLE_GREY = 1000  # Circle grey value (SLM1 marker)
RADIUS_PX = 350     # Circle radius in pixels
DX = -500         # Shift right (+) or left (-) in pixels
DY = -60            # Shift down (+) or up (-) in pixels
X_THICKNESS = 60    # Thickness of the cross lines in pixels
# ---------------------------------------

# --- user settings (SLM2: full control; defaults mirror SLM1) ---
CIRCLE2_GREY = 1022  # Circle grey value (SLM2 marker; distinct from SLM1)
RADIUS_PX_2 = 0
DX2 = +480          # mirrored horizontally vs SLM1 default
DY2 = -60           # same vertical offset by default
X_THICKNESS_2 = 30
# ---------------------------------------------------------------

def write_headered_csv(path, W, H, data):
    header_row = [""] + [str(x) for x in range(W)]
    y_headers = [str(y) for y in range(H)]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header_row)
        for y in range(H):
            writer.writerow([y_headers[y]] + data[y, :].tolist())

def make_circle_with_X_array(W, H, bg_grey, circle_grey, radius_px, dx=0, dy=0, x_thickness=10, x_grey=None):
    """
    Returns a full HxW array filled with bg_grey, with a circle + X written at (dx,dy).
    If x_grey is None, uses circle_grey for the X as well.
    """
    cy = H // 2 + dy
    cx = W // 2 + dx
    yy, xx = np.ogrid[:H, :W]
    arr = np.full((H, W), bg_grey, dtype=np.int32)

    # Circle mask
    circle_mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
    arr[circle_mask] = circle_grey

    # Edge mask (broad ring near boundary)
    edge_mask = np.abs((xx - cx) ** 2 + (yy - cy) ** 2 - radius_px ** 2) <= (2 * x_thickness * radius_px)
    arr[edge_mask] = circle_grey

    # Cross (X) inside circle
    if x_thickness > 0:
        diag1 = np.abs((yy - cy) - (xx - cx)) <= x_thickness
        diag2 = np.abs((yy - cy) + (xx - cx)) <= x_thickness
        cross_mask = circle_mask & (diag1 | diag2)
        arr[cross_mask] = circle_grey if (x_grey is None) else x_grey

    return arr

def main():
    # Start from a pure background canvas
    base = np.full((H, W), BG_GREY, dtype=np.int32)

    # --- SLM1 layer (uses your original parameters as-is) ---
    slm1 = make_circle_with_X_array(
        W, H,
        BG_GREY, CIRCLE_GREY, RADIUS_PX,
        DX, DY, X_THICKNESS,
        x_grey=CIRCLE_GREY
    )

    # Composite SLM1 onto base
    m1 = (slm1 != BG_GREY)
    base[m1] = slm1[m1]

    # --- SLM2 layer (independent control; defaults mirror SLM1) ---
    slm2 = make_circle_with_X_array(
        W, H,
        BG_GREY, CIRCLE2_GREY, RADIUS_PX_2,
        DX2, DY2, X_THICKNESS_2,
        x_grey=CIRCLE2_GREY
    )

    # Composite SLM2 onto base, but do NOT overwrite SLM1 (SLM1 priority)
    m2 = (slm2 != BG_GREY) & (base == BG_GREY)
    base[m2] = slm2[m2]

    # Save one CSV containing BOTH masks
    write_headered_csv(OUTPUT_CSV, W, H, base)
    print(f"Saved combined SLM1+SLM2 pattern to {OUTPUT_CSV}")
    print(f"Legend — background: {BG_GREY}, SLM1 region: {CIRCLE_GREY}, SLM2 region: {CIRCLE2_GREY}")

    # Optional: quick counts
    n1 = int(np.sum(base == CIRCLE_GREY))
    n2 = int(np.sum(base == CIRCLE2_GREY))
    print(f"SLM1 pixels: {n1}, SLM2 pixels: {n2}")

if __name__ == "__main__":
    main()

# import numpy as np
# import csv

# # --- user settings ---
# W, H = 1920, 1200
# OUTPUT_CSV = r"Generated SLM Patterns\SLM2_final.csv"

# BG_GREY = 684        # background grey level
# REGION_GREY = 1022   # value inside circular region

# CENTER_X = W // 2 + 480  # base X center
# CENTER_Y = H // 2        # base Y center
# DX = -160                # shift right (+) / left (-)
# DY = -120                   # shift down (+) / up (-)
# RADIUS_PX = 400          # radius of circular region
# # ----------------------

# def write_headered_csv(path, W, H, data):
#     header_row = [""] + [str(x) for x in range(W)]
#     y_headers = [str(y) for y in range(H)]
#     with open(path, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(header_row)
#         for y in range(H):
#             writer.writerow([y_headers[y]] + data[y, :].tolist())

# def make_circular_region(W, H, cx, cy, radius_px,
#                          bg_grey=BG_GREY, region_grey=REGION_GREY):
#     yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
#     arr = np.full((H, W), bg_grey, dtype=np.int32)

#     # circular mask (with dx, dy shift)
#     mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
#     arr[mask] = region_grey

#     return arr

# def main():
#     # apply dx, dy shifts to center
#     cx = CENTER_X + DX
#     cy = CENTER_Y + DY

#     arr = make_circular_region(W, H, cx, cy, RADIUS_PX,
#                                bg_grey=BG_GREY, region_grey=REGION_GREY)
#     write_headered_csv(OUTPUT_CSV, W, H, arr)
#     print(f"Saved circular region mask to {OUTPUT_CSV}")
#     print(f"Center=({cx},{cy}), Radius={RADIUS_PX}, Value={REGION_GREY}")

# if __name__ == "__main__":
#     main()


# import numpy as np
# import csv

# # --- user settings ---
# INPUT_CSV  = r"Generated SLM Patterns/SLM2_spiral.csv"
# OUTPUT_CSV = r"Generated SLM Patterns/SLM2_final.csv"
# INSIDE_VAL = 1022
# OUTSIDE_VAL = 684
# # ----------------------

# def load_csv(path):
#     """Load CSV into numpy array (strip header and row index)."""
#     return np.genfromtxt(path, delimiter=",", skip_header=1, usecols=range(1,1921))

# def write_headered_csv(path, arr):
#     """Save with header row + indices (same format as input)."""
#     H, W = arr.shape
#     header_row = [""] + [str(x) for x in range(W)]
#     with open(path, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(header_row)
#         for y in range(H):
#             writer.writerow([y] + arr[y, :].tolist())

# def main():
#     arr = load_csv(INPUT_CSV)
#     H, W = arr.shape

#     # Background is most common value
#     vals, counts = np.unique(arr, return_counts=True)
#     background_val = vals[np.argmax(counts)]

#     # Mask of candidate inside pixels
#     mask = arr != background_val
#     ys, xs = np.where(mask)

#     if len(xs) == 0:
#         raise RuntimeError("No circle found!")

#     # Estimate circle from bounding box
#     x_min, x_max = xs.min(), xs.max()
#     y_min, y_max = ys.min(), ys.max()
#     cx = (x_min + x_max) // 2
#     cy = (y_min + y_max) // 2
#     radius = int(0.5 * max(x_max - x_min, y_max - y_min))

#     # Build perfect circle mask
#     yy, xx = np.mgrid[:H, :W]
#     circle_mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2

#     # Fill clean output
#     out = np.full((H, W), OUTSIDE_VAL, dtype=np.int32)
#     out[circle_mask] = INSIDE_VAL

#     write_headered_csv(OUTPUT_CSV, out)
#     print(f"Saved uniform circle mask to {OUTPUT_CSV}")

# if __name__ == "__main__":
#     main()

# import numpy as np
# import csv
# from scipy import ndimage

# # --- user settings ---
# COMBINED_CSV = r"Generated SLM Patterns\SLM1_SLM2_combined.csv"
# OUTPUT_CSV   = r"Generated SLM Patterns\SLM1_SLM2_grating.csv"
# SLM1_GREY    = 1022
# SLM2_GREY0   = 0
# SLM2_GREY1   = 200
# PITCH        = 12
# ANGLE_DEG    = 0   # 0 = vertical bars, 90 = horizontal bars, arbitrary angle allowed

# def load_combined_mask(csv_path):
#     """Load rectangular CSV into numpy array, treating blanks as 0."""
#     arr = np.genfromtxt(csv_path, delimiter=",", filling_values=0, dtype=np.int32)
#     return arr

# def detect_slm_regions(mask, circle_val=1022):
#     """Detect SLM1 and SLM2 circles as the two largest blobs of circle_val."""
#     binary = (mask == circle_val).astype(np.uint8)
#     labeled, nfeat = ndimage.label(binary)
#     objs = ndimage.find_objects(labeled)

#     regions = []
#     for i, slc in enumerate(objs, start=1):
#         coords = np.argwhere(labeled[slc] == i)
#         coords[:, 0] += slc[0].start
#         coords[:, 1] += slc[1].start
#         cx = coords[:, 1].mean()
#         area = coords.shape[0]
#         regions.append((i, cx, area, coords))

#     # sort by area, keep 2 biggest blobs
#     regions.sort(key=lambda r: r[2], reverse=True)
#     top2 = regions[:2]

#     # sort left→right
#     top2.sort(key=lambda r: r[1])
#     slm1, slm2 = top2[0], top2[1]

#     return slm1, slm2

# def generate_binary_grating_for_region(shape, coords, grey0, grey1, pitch, angle_deg=0):
#     """Apply rotated binary grating inside the detected circle coords."""
#     H, W = shape
#     mask = np.zeros((H, W), dtype=np.uint16)

#     # rotation in radians
#     theta = np.deg2rad(angle_deg)
#     cos_t, sin_t = np.cos(theta), np.sin(theta)

#     ys, xs = coords[:, 0], coords[:, 1]

#     # rotate coordinates (around origin)
#     u = xs * cos_t + ys * sin_t

#     # assign greys based on rotated coordinate
#     pattern = np.where((u // pitch) % 2 == 0, grey0, grey1)
#     mask[ys, xs] = pattern

#     return mask

# # if __name__ == "__main__":
# #     base_mask = load_combined_mask(COMBINED_CSV)
# #     slm1, slm2 = detect_slm_regions(base_mask)

# #     H, W = base_mask.shape
# #     frame = np.full((H, W), SLM1_GREY, dtype=np.uint16)

# #     slm2_mask = generate_binary_grating_for_region(
# #         (H, W), slm2[3], SLM2_GREY0, SLM2_GREY1, PITCH, ANGLE_DEG
# #     )
# #     frame[slm2_mask > 0] = slm2_mask[slm2_mask > 0]

# #     np.savetxt(OUTPUT_CSV, frame, fmt="%d", delimiter=",")
# #     print(f"Saved binary grating with pitch {PITCH}, angle {ANGLE_DEG}° to {OUTPUT_CSV}")

# if __name__ == "__main__":
#     base_mask = load_combined_mask(COMBINED_CSV)
#     slm1, slm2 = detect_slm_regions(base_mask)

#     H, W = base_mask.shape

#     # --- greys for each region ---
#     SLM1_OPEN = 1023   # amplitude side "transparent" grey
#     SLM2_BG   = 682    # neutral grey for phase SLM background (flat phase)

#     # start from dark background
#     frame = np.zeros((H, W), dtype=np.uint16)

#     # SLM1 region (amplitude only): set to transparent/open
#     frame[slm1[3][:, 0], slm1[3][:, 1]] = SLM1_OPEN

#     # SLM2 region (phase only): set to neutral background
#     frame[slm2[3][:, 0], slm2[3][:, 1]] = SLM2_BG

#     # generate SLM2 binary grating
#     slm2_mask = generate_binary_grating_for_region(
#         (H, W), slm2[3], SLM2_GREY0, SLM2_GREY1, PITCH, ANGLE_DEG
#     )
#     frame[slm2_mask > 0] = slm2_mask[slm2_mask > 0]

#     np.savetxt(OUTPUT_CSV, frame, fmt="%d", delimiter=",")
#     print(f"Saved binary grating with pitch {PITCH}, angle {ANGLE_DEG}° to {OUTPUT_CSV}")
#     print(f"SLM1 set to open ({SLM1_OPEN}), SLM2 background set to neutral phase ({SLM2_BG})")




