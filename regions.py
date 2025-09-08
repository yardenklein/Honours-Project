# regions.py
import json, csv, os
import numpy as np

# ------------------- I/O for your headered CSVs -------------------
def read_headered_csv(path):
    with open(path, "r", newline="") as f:
        rows = [row for row in csv.reader(f) if row]
    header_row = rows[0]           # first row = X headers (with an empty first cell)
    y_headers  = [r[0] for r in rows[1:]]
    data_rows  = [r[1:] for r in rows[1:]]
    data = np.array([[int(x.strip()) for x in row] for row in data_rows], dtype=np.int32)
    return header_row, y_headers, data

def write_headered_csv(path, header_row, y_headers, data):
    H, W = data.shape
    if len(header_row) != W + 1:
        first_cell = header_row[0] if header_row else ""
        header_row = [first_cell] + [str(i) for i in range(W)]
    if len(y_headers) != H:
        y_headers = [str(i) for i in range(H)]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header_row)
        for y in range(H):
            w.writerow([y_headers[y]] + data[y, :].tolist())

# ------------------- Circle utilities -------------------
def make_circle_mask(xc, yc, r, shape):
    H, W = shape
    yy, xx = np.ogrid[:H, :W]
    return (xx - xc)**2 + (yy - yc)**2 <= r*r

def mask_to_bbox_slices(mask):
    ys, xs = np.where(mask)
    if ys.size == 0:
        raise ValueError("Mask has no True pixels.")
    return slice(ys.min(), ys.max()+1), slice(xs.min(), xs.max()+1)

def embed_region(full_frame, region_phase, region_mask):
    """Place region_phase into full_frame where region_mask==True.
       region_phase may be full-frame or exactly the bbox size."""
    H, W = full_frame.shape
    if region_phase.shape == (H, W):
        full_frame[region_mask] = region_phase[region_mask]
        return full_frame
    ys, xs = mask_to_bbox_slices(region_mask)
    submask = region_mask[ys, xs]
    if region_phase.shape != submask.shape:
        raise ValueError(f"region_phase shape {region_phase.shape} must match region bbox {submask.shape} or full {full_frame.shape}")
    full_frame[ys, xs][submask] = region_phase[submask]
    return full_frame

# ------------------- Region manager -------------------
class RegionManager:
    def __init__(self, slm_w, slm_h, params_json):
        """
        params_json format:
        {
          "env": {"xc": 960, "yc": 600, "r": 280},
          "nn":  {"xc": 480, "yc": 600, "r": 260}
        }
        """
        self.W = slm_w
        self.H = slm_h
        with open(params_json, "r") as f:
            p = json.load(f)
        self.env = p["env"]
        self.nn  = p["nn"]

        self.env_mask = make_circle_mask(self.env["xc"], self.env["yc"], self.env["r"], (self.H, self.W))
        self.nn_mask  = make_circle_mask(self.nn["xc"],  self.nn["yc"],  self.nn["r"],  (self.H, self.W))

        self.env_bbox = mask_to_bbox_slices(self.env_mask)
        self.nn_bbox  = mask_to_bbox_slices(self.nn_mask)

    def blank_frame(self, dtype=np.float32):
        return np.zeros((self.H, self.W), dtype=dtype)

    def env_box_shape(self):
        y, x = self.env_bbox
        return (y.stop - y.start, x.stop - x.start)

    def nn_box_shape(self):
        y, x = self.nn_bbox
        return (y.stop - y.start, x.stop - x.start)

    def embed_env(self, full_frame, env_phase_box):
        return embed_region(full_frame, env_phase_box, self.env_mask)

    def embed_nn(self, full_frame, nn_phase_box):
        return embed_region(full_frame, nn_phase_box, self.nn_mask)

