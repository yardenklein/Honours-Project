import numpy as np
import csv

# --- user settings ---
SLM1_CSV = "SLM1_maybe.csv"   # SLM1 region CSV
SLM2_CSV = "SLM2_final.csv"            # SLM2 region CSV
OUTPUT_CSV = "SLM1_SLM2_combined.csv"

BG_GREY = 684
REGION_GREY = 1022

# --- load CSVs ---
def load_csv(path):
    arr = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=range(1,1921))
    return arr.astype(np.int32)

slm1 = load_csv(SLM1_CSV)
slm2 = load_csv(SLM2_CSV)

H, W = slm1.shape

# --- merge ---
combined = np.full((H, W), BG_GREY, dtype=np.int32)
mask1 = slm1 == REGION_GREY
mask2 = slm2 == REGION_GREY

combined[mask1] = REGION_GREY
combined[mask2] = REGION_GREY  # overwrites background with region

# --- save combined CSV ---
def write_headered_csv(path, W, H, data):
    header_row = [""] + [str(x) for x in range(W)]
    y_headers = [str(y) for y in range(H)]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header_row)
        for y in range(H):
            writer.writerow([y_headers[y]] + data[y, :].tolist())

write_headered_csv(OUTPUT_CSV, W, H, combined)
print(f"Saved combined mask to {OUTPUT_CSV}")
