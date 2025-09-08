#!/usr/bin/env python3
import csv, json, os, math
import numpy as np

# ---------- I/O for your headered CSVs ----------
def read_headered_csv(path):
    with open(path, "r", newline="") as f:
        rows = [row for row in csv.reader(f) if row]
    # first row = X headers, first col = Y headers
    data_rows = [r[1:] for r in rows[1:]]
    data = np.array([[int(x.strip()) for x in row] for row in data_rows], dtype=np.int32)
    return data  # HxW

# ---------- simple morphology (no scipy) ----------
def erode_8(mask: np.ndarray) -> np.ndarray:
    H, W = mask.shape
    er = mask.copy()
    # 8-neighborhood erosion via AND of shifts
    er[:-1, :] &= mask[1:, :]     # up
    er[1:, :]  &= mask[:-1, :]    # down
    er[:, :-1] &= mask[:, 1:]     # left
    er[:, 1:]  &= mask[:, :-1]    # right
    er[:-1, :-1] &= mask[1:, 1:]  # up-left
    er[:-1, 1:]  &= mask[1:, :-1] # up-right
    er[1:, :-1]  &= mask[:-1, 1:] # down-left
    er[1:, 1:]   &= mask[:-1, :-1]# down-right
    return er

def mask_boundary(mask: np.ndarray) -> np.ndarray:
    inner = erode_8(mask)
    return mask & (~inner)

# ---------- circle inference ----------
def infer_circle_from_csv(csv_path):
    img = read_headered_csv(csv_path)        # 0..1023 (usually)
    H, W = img.shape

    # 1) background (fill) = most frequent value
    #    robust if outside wasn’t exactly 0
    vals, counts = np.unique(img, return_counts=True)
    bg_val = vals[np.argmax(counts)]

    # 2) binary mask: everything not background
    #    (if your patch is amplitude-mod or slightly noisy, tighten this)
    mask = (img != bg_val)

    # Optional cleanup: ignore tiny specks
    if mask.sum() < 10:
        raise ValueError(f"No foreground found in {csv_path} (mask too small).")

    # 3) centroid (xc, yc) via moments
    ys, xs = np.nonzero(mask)
    yc = ys.mean()
    xc = xs.mean()

    # 4) radius from area
    r_area = math.sqrt(mask.sum() / math.pi)

    # 5) radius from boundary mean (more shape-faithful)
    edge = mask_boundary(mask)
    eys, exs = np.nonzero(edge)
    if eys.size > 0:
        r_edge = np.mean(np.hypot(exs - xc, eys - yc))
        r = float(r_edge)
    else:
        r = float(r_area)

    # 6) pack results (pixel coords; csv indexing is x=cols, y=rows)
    return {
        "xc": float(xc),
        "yc": float(yc),
        "r":  float(r),
        "h":  int(H),
        "w":  int(W),
        "bg_value": int(bg_val),
        "area_radius": float(r_area)
    }

def main():
    SLM1 = r"Generated SLM Patterns\centre_of_SLM_1.csv"  # <- change
    SLM2 = r"Generated SLM Patterns\centre_of_SLM_2.csv"  # <- change

    env = infer_circle_from_csv(SLM1)
    nn  = infer_circle_from_csv(SLM2)

    # quick sanity checks
    print("[ENV] xc={:.2f}, yc={:.2f}, r≈{:.2f}, bg={}".format(env["xc"], env["yc"], env["r"], env["bg_value"]))
    print("[ NN] xc={:.2f}, yc={:.2f}, r≈{:.2f}, bg={}".format(nn["xc"],  nn["yc"],  nn["r"],  nn["bg_value"]))

    # write a reusable params file
    params = {"env": {"xc": env["xc"], "yc": env["yc"], "r": env["r"]},
              "nn":  {"xc": nn["xc"],  "yc": nn["yc"],  "r": nn["r"]},
              "frame": {"w": env["w"], "h": env["h"]}}
    with open("slm_regions.json", "w") as f:
        json.dump(params, f, indent=2)
    print("Saved region params -> slm_regions.json")

if __name__ == "__main__":
    main()
