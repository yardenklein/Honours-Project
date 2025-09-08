# #!/usr/bin/env python3
# import csv
# import numpy as np

import matplotlib.pyplot as plt

# # --- user settings ---
# INPUT_CSV  = r"Generated SLM Patterns\oam+_7_8bit.csv"     # path to your input CSV
# OUTPUT_CSV = r"Generated SLM Patterns\oam+_7_8bit_circ_200.csv"  # path for the output CSV
# RADIUS_PX  = 200      # circle radius in pixels
# DX         = -100     # +right, -left shift in pixels
# DY         = -100    # +down, -up shift in pixels
# FILL_VALUE = 0        # phase value outside the circle
# # ----------------------

# def read_headered_csv(path):
#     """Reads a CSV whose first row is X headers (col 1..N) and first column is Y headers."""
#     with open(path, "r", newline="") as f:
#         reader = csv.reader(f)
#         rows = [row for row in reader if len(row) > 0]

#     header_row = rows[0]  # X header row
#     y_headers = []
#     data_rows = []
#     for r in rows[1:]:
#         if not r:
#             continue
#         y_headers.append(r[0])
#         data_rows.append(r[1:])

#     data = np.array([[int(x.strip()) for x in row] for row in data_rows], dtype=np.int32)
#     return header_row, y_headers, data

# def write_headered_csv(path, header_row, y_headers, data):
#     """Writes CSV with the same header format: first row X headers, first column Y headers."""
#     H, W = data.shape
#     if len(header_row) != W + 1:
#         first_cell = header_row[0] if len(header_row) > 0 else ""
#         header_row = [first_cell] + [str(i) for i in range(W)]
#     if len(y_headers) != H:
#         y_headers = [str(i) for i in range(H)]

#     with open(path, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(header_row)
#         for y in range(H):
#             row = [y_headers[y]] + data[y, :].tolist()
#             writer.writerow(row)

# def apply_shifted_circular_aperture(data, radius_px, dx=0, dy=0, fill_value=0):
#     """Keep values inside a shifted circle; set outside to fill_value."""
#     H, W = data.shape
#     cy = H // 2 + dy
#     cx = W // 2 + dx
#     yy, xx = np.ogrid[:H, :W]
#     mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
#     out = np.full_like(data, fill_value)
#     out[mask] = data[mask]
#     return out

# def main():
#     header_row, y_headers, data = read_headered_csv(INPUT_CSV)
#     print(f"Loaded data: shape={data.shape}, min={data.min()}, max={data.max()}")

#     cut = apply_shifted_circular_aperture(data, RADIUS_PX, dx=DX, dy=DY, fill_value=FILL_VALUE)
#     write_headered_csv(OUTPUT_CSV, header_row, y_headers, cut)
#     print(f"Wrote shifted circular-cut CSV to: {OUTPUT_CSV}")

# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
# import csv
# import numpy as np

# # --- user settings ---
# INPUT_CSV   = r"Generated SLM Patterns\centre_of_SLM_1_new_r.csv"        # path to your input CSV
# OUTPUT_CSV  = r"Generated SLM Patterns\centre_of_SLM1.csv"  # output CSV
# RADIUS_PX   = 2000        # circle radius of the cut-out (pixels)
# DX          = 0    # +right, -left shift of the pasted patch (pixels)
# DY          =  0     # +down, -up shift of the pasted patch (pixels)
# FILL_VALUE  = 682           # "black" background value
# # ----------------------

# def read_headered_csv(path):
#     """Reads CSV with X headers in row 0 and Y headers in col 0.
#     Returns: header_row (list[str]), y_headers (list[str]), data (H,W int32)."""
#     with open(path, "r", newline="") as f:
#         reader = csv.reader(f)
#         rows = [row for row in reader if len(row) > 0]

#     header_row = rows[0]
#     y_headers, data_rows = [], []
#     for r in rows[1:]:
#         y_headers.append(r[0])
#         data_rows.append(r[1:])
#     data = np.array([[int(x.strip()) for x in row] for row in data_rows], dtype=np.int32)
#     return header_row, y_headers, data

# def write_headered_csv(path, header_row, y_headers, data):
#     """Writes CSV with X header row and Y header col."""
#     H, W = data.shape
#     if len(header_row) != W + 1:
#         first_cell = header_row[0] if header_row else ""
#         header_row = [first_cell] + [str(i) for i in range(W)]
#     if len(y_headers) != H:
#         y_headers = [str(i) for i in range(H)]
#     with open(path, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(header_row)
#         for y in range(H):
#             writer.writerow([y_headers[y]] + data[y, :].tolist())

# def _wrap_to_pi(x):
#     """Wrap to (-pi, pi]."""
#     return (x + np.pi) % (2*np.pi) - np.pi

# def find_vortex_center(data):
#     """
#     Estimate singularity (vortex) center from a wrapped phase-like map.
#     Works even if data is not exactly 0..2π as long as it's monotonic-ish around the centre.
#     Returns (cy, cx) as floats.
#     """
#     # Map to [0, 2π) by linear scaling (robust enough for locating the winding)
#     dmin, dmax = int(data.min()), int(data.max())
#     if dmax == dmin:
#         # Degenerate; just return geometric centre
#         H, W = data.shape
#         return (H/2.0, W/2.0)
#     phase = (data.astype(np.float64) - dmin) * (2*np.pi / (dmax - dmin))

#     # Compute winding number on each 2x2 cell by summing wrapped diffs around the loop
#     # cell corners: (y,x)-> (y,x+1)->(y+1,x+1)->(y+1,x)->(y,x)
#     p00 = phase[:-1, :-1]
#     p01 = phase[:-1, 1:]
#     p11 = phase[1:,  1:]
#     p10 = phase[1:,  :-1]

#     d1 = _wrap_to_pi(p01 - p00)
#     d2 = _wrap_to_pi(p11 - p01)
#     d3 = _wrap_to_pi(p10 - p11)
#     d4 = _wrap_to_pi(p00 - p10)
#     wind = d1 + d2 + d3 + d4  # ~ 2π * topological charge on that cell

#     # Find the cell with strongest |winding|
#     iy, ix = np.unravel_index(np.argmax(np.abs(wind)), wind.shape)
#     # Sub-cell centre (add 0.5 to get pixel-centred coordinates)
#     cy = iy + 0.5
#     cx = ix + 0.5
#     return cy, cx

# def make_circular_indices(H, W, cy, cx, radius):
#     """Return arrays (ys, xs) of integer source indices inside a circle centered at (cy, cx)."""
#     y0 = max(int(np.floor(cy - radius)), 0)
#     y1 = min(int(np.ceil (cy + radius)), H - 1)
#     x0 = max(int(np.floor(cx - radius)), 0)
#     x1 = min(int(np.ceil (cx + radius)), W - 1)
#     yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
#     mask = (xx - cx)**2 + (yy - cy)**2 <= radius**2
#     ys = yy[mask]
#     xs = xx[mask]
#     return ys, xs

# def paste_circular_patch(source, center_yx, radius_px, dx=0, dy=0, fill_value=0):
#     """
#     Copy a circular patch from SOURCE around center (cy, cx) and paste it
#     onto a black canvas at (cy+dy, cx+dx) keeping the internal structure intact.
#     """
#     H, W = source.shape
#     cy, cx = center_yx
#     # integer arrays of source pixels inside the circle (around the vortex)
#     src_ys, src_xs = make_circular_indices(H, W, cy, cx, radius_px)

#     # Compute offsets of each pixel from the patch centre
#     off_y = src_ys.astype(np.int32) - int(np.round(cy))
#     off_x = src_xs.astype(np.int32) - int(np.round(cx))

#     # Destination centre
#     dcy = int(np.round(cy)) + int(dy)
#     dcx = int(np.round(cx)) + int(dx)

#     # Destination coordinates for each pixel in the patch
#     dst_ys = dcy + off_y
#     dst_xs = dcx + off_x

#     # Prepare output (all black)
#     out = np.full_like(source, fill_value)

#     # Bounds check and paste
#     inb = (dst_ys >= 0) & (dst_ys < H) & (dst_xs >= 0) & (dst_xs < W)
#     out[dst_ys[inb], dst_xs[inb]] = source[src_ys[inb], src_xs[inb]]
#     return out

# def main():
#     header_row, y_headers, data = read_headered_csv(INPUT_CSV)
#     H, W = data.shape
#     print(f"Loaded: shape={data.shape}, min={data.min()}, max={data.max()}")

#     # 1) Find vortex (singularity) centre in the original spiral
#     cy, cx = find_vortex_center(data)
#     print(f"Detected vortex centre ~ (y={cy:.2f}, x={cx:.2f})")

# # Print and save the exact circle coordinates
#     circle_info = {
#         "center_y": cy,
#         "center_x": cx,
#         "radius_px": RADIUS_PX,
#         "dx": DX,
#         "dy": DY
#     }
    
#     print(f"Circle coordinates for patching: {circle_info}")

#     # 2) Build output: black background + pasted circular patch from the detected centre
#     out = paste_circular_patch(
#         source=data,
#         center_yx=(cy, cx),
#         radius_px=RADIUS_PX,
#         dx=DX,
#         dy=DY,
#         fill_value=FILL_VALUE,
#     )

#     # 3) Save with headers
#     write_headered_csv(OUTPUT_CSV, header_row, y_headers, out)
#     print(f"Wrote: {OUTPUT_CSV}")

#     import matplotlib.pyplot as plt
#     plt.imshow(out, cmap='gray')
#     plt.title("Pasted Circular Patch Output")
#     plt.colorbar()
#     plt.show()

# if __name__ == "__main__":
#     main()


import numpy as np
import csv

# --- user settings ---
W, H = 1920, 1200  # Output size
OUTPUT_CSV = r"Generated SLM Patterns\SLM1_maybe.csv"
BG_GREY = 682      # Background grey value
CIRCLE_GREY = 1022 # Circle grey value
RADIUS_PX = 250   # Circle radius in pixels
DX = -460             # Shift right (+) or left (-) in pixels
DY = -40           # Shift down (+) or up (-) in pixels
X_THICKNESS = 60   # Thickness of the cross lines in pixels
# ---------------------

def write_headered_csv(path, W, H, data):
    header_row = [""] + [str(x) for x in range(W)]
    y_headers = [str(y) for y in range(H)]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header_row)
        for y in range(H):
            writer.writerow([y_headers[y]] + data[y, :].tolist())

def make_circle_pattern(W, H, bg_grey, circle_grey, radius_px, dx=0, dy=0):
    # Center of the circle (with shift)
    cy = H // 2 + DY
    cx = W // 2 + DX
    yy, xx = np.ogrid[:H, :W]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
    arr = np.full((H, W), bg_grey, dtype=np.int32)
    arr[mask] = circle_grey
    return arr


def make_circle_with_X(W, H, bg_grey, circle_grey, radius_px, dx=0, dy=0, x_thickness=10, x_grey=684):
    cy = H // 2 + DY
    cx = W // 2 + DX
    yy, xx = np.ogrid[:H, :W]
    arr = np.full((H, W), bg_grey, dtype=np.int32)

    # Circle mask
    circle_mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
    arr[circle_mask] = circle_grey

    # Edge mask (make the edge of the circle max intensity)
    edge_mask = np.abs((xx - cx) ** 2 + (yy - cy) ** 2 - radius_px ** 2) <= (8 * x_thickness * radius_px)
    arr[edge_mask] = circle_grey

    # Cross (X) mask (lowest greyscale value)
    diag1 = np.abs((yy - cy) - (xx - cx)) <= x_thickness
    diag2 = np.abs((yy - cy) + (xx - cx)) <= x_thickness
    cross_mask = (circle_mask) & (diag1 | diag2)
    arr[cross_mask] = x_grey  # Overwrite with lowest value

    return arr

def main():
    arr = make_circle_with_X(W, H, BG_GREY, CIRCLE_GREY, RADIUS_PX, DX, DY, X_THICKNESS)
    write_headered_csv(OUTPUT_CSV, W, H, arr)
    print(f"Saved pattern to {OUTPUT_CSV}")

    # Optional: visualize
    # plt.imshow(arr, cmap='gray')
    # plt.title("Simple Circle Pattern")
    # plt.colorbar()
    # plt.show()

if __name__ == "__main__":
    main()

# #!/usr/bin/env python3
# #!/usr/bin/env python3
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



# import numpy as np
# import csv

# # --- user settings (SLM1: unchanged) ---
# W, H = 1920, 1200  # Output size
# OUTPUT_CSV = r"Generated SLM Patterns\SLM1.csv"
# BG_GREY = 682      # Background grey value
# CIRCLE_GREY = 1022  # Circle grey value (SLM1 marker)
# RADIUS_PX = 350     # Circle radius in pixels
# DX = -500         # Shift right (+) or left (-) in pixels
# DY = -60            # Shift down (+) or up (-) in pixels
# X_THICKNESS = 60    # Thickness of the cross lines in pixels
# # ---------------------------------------

# # --- user settings (SLM2: full control; defaults mirror SLM1) ---
# CIRCLE2_GREY = 1022  # Circle grey value (SLM2 marker; distinct from SLM1)
# RADIUS_PX_2 = 0
# DX2 = +480          # mirrored horizontally vs SLM1 default
# DY2 = -60           # same vertical offset by default
# X_THICKNESS_2 = 30
# # ---------------------------------------------------------------

# def write_headered_csv(path, W, H, data):
#     header_row = [""] + [str(x) for x in range(W)]
#     y_headers = [str(y) for y in range(H)]
#     with open(path, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(header_row)
#         for y in range(H):
#             writer.writerow([y_headers[y]] + data[y, :].tolist())

# def make_circle_with_X_array(W, H, bg_grey, circle_grey, radius_px, dx=0, dy=0, x_thickness=10, x_grey=None):
#     """
#     Returns a full HxW array filled with bg_grey, with a circle + X written at (dx,dy).
#     If x_grey is None, uses circle_grey for the X as well.
#     """
#     cy = H // 2 + dy
#     cx = W // 2 + dx
#     yy, xx = np.ogrid[:H, :W]
#     arr = np.full((H, W), bg_grey, dtype=np.int32)

#     # Circle mask
#     circle_mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius_px ** 2
#     arr[circle_mask] = circle_grey

#     # Edge mask (broad ring near boundary)
#     edge_mask = np.abs((xx - cx) ** 2 + (yy - cy) ** 2 - radius_px ** 2) <= (2 * x_thickness * radius_px)
#     arr[edge_mask] = circle_grey

#     # Cross (X) inside circle
#     if x_thickness > 0:
#         diag1 = np.abs((yy - cy) - (xx - cx)) <= x_thickness
#         diag2 = np.abs((yy - cy) + (xx - cx)) <= x_thickness
#         cross_mask = circle_mask & (diag1 | diag2)
#         arr[cross_mask] = circle_grey if (x_grey is None) else x_grey

#     return arr

# def main():
#     # Start from a pure background canvas
#     base = np.full((H, W), BG_GREY, dtype=np.int32)

#     # --- SLM1 layer (uses your original parameters as-is) ---
#     slm1 = make_circle_with_X_array(
#         W, H,
#         BG_GREY, CIRCLE_GREY, RADIUS_PX,
#         DX, DY, X_THICKNESS,
#         x_grey=CIRCLE_GREY
#     )

#     # Composite SLM1 onto base
#     m1 = (slm1 != BG_GREY)
#     base[m1] = slm1[m1]

#     # --- SLM2 layer (independent control; defaults mirror SLM1) ---
#     slm2 = make_circle_with_X_array(
#         W, H,
#         BG_GREY, CIRCLE2_GREY, RADIUS_PX_2,
#         DX2, DY2, X_THICKNESS_2,
#         x_grey=CIRCLE2_GREY
#     )

#     # Composite SLM2 onto base, but do NOT overwrite SLM1 (SLM1 priority)
#     m2 = (slm2 != BG_GREY) & (base == BG_GREY)
#     base[m2] = slm2[m2]

#     # Save one CSV containing BOTH masks
#     write_headered_csv(OUTPUT_CSV, W, H, base)
#     print(f"Saved combined SLM1+SLM2 pattern to {OUTPUT_CSV}")
#     print(f"Legend — background: {BG_GREY}, SLM1 region: {CIRCLE_GREY}, SLM2 region: {CIRCLE2_GREY}")

#     # Optional: quick counts
#     n1 = int(np.sum(base == CIRCLE_GREY))
#     n2 = int(np.sum(base == CIRCLE2_GREY))
#     print(f"SLM1 pixels: {n1}, SLM2 pixels: {n2}")

# if __name__ == "__main__":
#     main()


# #!/usr/bin/env python3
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



# #!/usr/bin/env python3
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
