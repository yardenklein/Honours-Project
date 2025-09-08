# #show_csv_dvi.py
# import ctypes, time

# DLL_PATH   = r"dll\x64\SLMFunc.dll"          # use x86 DLL if your Python is 32-bit
# CSV_PATH   = r"Generated SLM Patterns\merged_SLM_fixing.csv"  # headered CSV, full-frame
# DISPLAY_NO = 2                                # change if your SLM isn't display #2
# FLAG_NONE  = 0
# FLAG_RATE120 = 0x20000000                     # use if you have the 120 Hz option

# dll = ctypes.cdll.LoadLibrary(DLL_PATH)

# # pick display number
# dno = DISPLAY_NO

# # 1) open SLM display
# ret = dll.SLM_Disp_Open(ctypes.c_int32(dno))
# assert ret == 0, f"SLM_Disp_Open failed: {ret}"

# # 2) load CSV directly in DVI mode (ANSI path version)
# csv_bytes = CSV_PATH.encode("mbcs")  # Windows ANSI
# ret = dll.SLM_Disp_ReadCSV_A(ctypes.c_int32(dno),
#                              ctypes.c_uint32(FLAG_NONE),  # or FLAG_RATE120
#                              ctypes.c_char_p(csv_bytes))
# assert ret == 0, f"SLM_Disp_ReadCSV_A failed: {ret}"
# print("Pattern loaded to SLM display. Go check the beam...")

# try:
#     input("Press Enter to close (pattern will disappear when this app exits in DVI mode)...")
# finally:
#     dll.SLM_Disp_Close(ctypes.c_int32(dno))

# merge_regions.py
# import csv, json
# import numpy as np

# # ---- paths (edit) ----
# CSV_PATH_1 = r"Generated SLM Patterns\centre_of_SLM_1.csv"
# CSV_PATH_2 = r"Generated SLM Patterns\centre_of_SLM_2.csv"
# REGIONS_JSON = r"slm_regions.json"
# OUT_CSV      = r"Generated SLM Patterns\merged_SLM_fixing.csv"

# # ---- CSV I/O for headered Santec format ----
# def load_headered_csv_uint16(path):
#     """Row0 = X headers (with 'Y/X' in col0), Col0 of each row = Y header."""
#     rows = []
#     with open(path, "r", newline="") as f:
#         rdr = csv.reader(f)
#         for r in rdr:
#             if r:
#                 rows.append(r)
#     if not rows:
#         raise ValueError(f"{path} is empty")

#     data_rows = [r[1:] for r in rows[1:]]  # drop header row & first col
#     arr = np.array([[int(x.strip()) for x in row] for row in data_rows], dtype=np.uint16)
#     return arr  # HxW, uint16 0..1023

# def write_headered_csv_uint16(path, arr):
#     """Write headered CSV that the Santec DLL accepts."""
#     H, W = arr.shape
#     with open(path, "w", newline="") as f:
#         w = csv.writer(f)
#         w.writerow(["Y/X"] + list(range(W)))      # X headers
#         for y in range(H):
#             w.writerow([y] + arr[y, :].tolist())  # Y header + row

# # ---- mask helper ----
# def make_circle_mask(xc, yc, r, shape):
#     H, W = shape
#     xc = int(round(xc)); yc = int(round(yc)); r = int(round(r))
#     yy, xx = np.ogrid[:H, :W]
#     return (xx - xc)**2 + (yy - yc)**2 <= r*r

# # ---- load regions ----
# with open(REGIONS_JSON, "r") as f:
#     params = json.load(f)

# # Panel/frame size (fallback to 1920x1200 if not stored)
# W = int(params.get("frame", {}).get("w", 1920))
# H = int(params.get("frame", {}).get("h", 1200))

# env = params["env"]  # {"xc","yc","r"}
# nn  = params["nn"]   # {"xc","yc","r"}

# # ---- load patterns ----
# pat1 = load_headered_csv_uint16(CSV_PATH_1)
# pat2 = load_headered_csv_uint16(CSV_PATH_2)
# assert pat1.shape == (H, W), f"SLM1 CSV shape {pat1.shape} != expected {(H,W)}"
# assert pat2.shape == (H, W), f"SLM2 CSV shape {pat2.shape} != expected {(H,W)}"

# # ---- build masks from JSON ----
# mask1 = make_circle_mask(env["xc"], env["yc"], env["r"], (H, W))
# mask2 = make_circle_mask(nn["xc"],  nn["yc"],  nn["r"],  (H, W))

# # ---- merge ----
# merged = np.zeros((H, W), dtype=np.uint16)  # background 0
# # SLM1 into its circle
# merged[mask1] = pat1[mask1]
# # SLM2 into its circle (takes priority on overlap, if any)
# overlap = mask1 & mask2
# if np.any(overlap) and not np.array_equal(pat1[overlap], pat2[overlap]):
#     print(f"[WARN] Regions overlap in {overlap.sum()} pixels; SLM2 values take priority.")
# merged[mask2] = pat2[mask2]

# # ---- save headered merged CSV ----
# write_headered_csv_uint16(OUT_CSV, merged)
# print(f"Merged CSV written to: {OUT_CSV}")

# # preview_and_push.py
# import json
# import numpy as np
# import matplotlib.pyplot as plt

# # ---------------- core from your snippet ----------------
# def disc_window(H, W, cx, cy, r, edge_px=0):
#     yy, xx = np.mgrid[:H, :W]
#     rr = np.hypot(xx - cx, yy - cy)
#     if edge_px <= 0:
#         return (rr <= r).astype(np.float32)
#     w = np.zeros((H, W), np.float32)
#     core = rr <= (r - edge_px)
#     rim  = (rr > (r - edge_px)) & (rr <= r)
#     w[core] = 1.0
#     t = (r - rr[rim]) / edge_px
#     w[rim] = 0.5 * (1 - np.cos(np.pi * t))   # raised-cosine taper
#     return w

# def carriers_in_disc(H, W, cx, cy, r, freqs_cpd, amps=None, phases=None, depth=0.6, edge_px=8):
#     yy, xx = np.mgrid[:H, :W]
#     xloc = (xx - cx) / (2.0 * r)    # [-0.5, 0.5] across disc
#     yloc = (yy - cy) / (2.0 * r)
#     if amps   is None: amps   = np.ones(len(freqs_cpd), np.float32)
#     if phases is None: phases = np.zeros(len(freqs_cpd), np.float32)
#     phi = np.zeros((H, W), np.float32)
#     for (fx, fy), a, ph in zip(freqs_cpd, amps, phases):
#         phi += a * np.cos(2*np.pi*(fx * xloc + fy * yloc) + ph)
#     win = disc_window(H, W, cx, cy, r, edge_px=edge_px)
#     phi = (depth * phi * win) % (2*np.pi)
#     return phi, win  # also return the amplitude window for FFT preview

# def build_two_disc_phase(json_path, env_freqs, nn_freqs, depth=0.6, edge_px=8):
#     p = json.load(open(json_path, "r"))
#     H = int(p.get("frame", {}).get("h", 1200))
#     W = int(p.get("frame", {}).get("w", 1920))
#     env = p["env"]; nn = p["nn"]

#     env_phi, env_win = carriers_in_disc(H, W, env["xc"], env["yc"], env["r"],
#                                         env_freqs, depth=depth, edge_px=edge_px)
#     nn_phi,  nn_win  = carriers_in_disc(H, W, nn ["xc"], nn ["yc"], nn ["r"],
#                                         nn_freqs,  depth=depth, edge_px=edge_px)

#     full_phi = (env_phi + nn_phi) % (2*np.pi)
#     amp_win  = np.clip(env_win + nn_win, 0, 1)  # amplitude aperture for FFT preview
#     return full_phi, amp_win  # phase (rad), amplitude mask (0/1)

# def phase_to_gray10(phase):
#     return np.uint16((np.mod(phase, 2*np.pi) / (2*np.pi)) * 1023.0 + 0.5)

# # ---------------- visualizers ----------------
# def show_phase(phase):
#     plt.figure(figsize=(7,4))
#     plt.imshow(phase, cmap='twilight', origin='lower')
#     plt.title("SLM phase (wrapped radians)")
#     plt.colorbar(label="rad")
#     plt.axis('off')
#     plt.show()

# def show_gray10(gray10):
#     plt.figure(figsize=(7,4))
#     plt.imshow(gray10, cmap='gray', origin='lower', vmin=0, vmax=1023)
#     plt.title("Mapped 10-bit grayscale (0–1023)")
#     plt.colorbar(label="code")
#     plt.axis('off')
#     plt.show()

# def show_fft_preview(phase, amp_win, log_eps=1e-6):
#     """
#     Very rough Fourier-plane preview: |FFT{ A * exp(i*phase) }|^2
#     Use only to check that spots split off DC & don’t overlap.
#     """
#     field = amp_win * np.exp(1j * phase)
#     U = np.fft.fftshift(np.fft.fft2(field))
#     I = np.abs(U)**2
#     Ilog = np.log(I + log_eps)
#     plt.figure(figsize=(6,6))
#     plt.imshow(Ilog, origin='lower')
#     plt.title("Fourier-plane preview (log intensity)")
#     plt.axis('off')
#     plt.show()

# # ---------------- example + optional push ----------------
# if __name__ == "__main__":
#     JSON = "slm_regions.json"

#     # choose non-overlapping carriers (cycles per *disc diameter*)
#     env_freqs = [(0.10, 0.00), (0.07, 0.06), (0.05, -0.08)]
#     nn_freqs  = [(0.00, 0.11), (-0.08, 0.05), (0.09, 0.03)]

#     phase, amp = build_two_disc_phase(JSON, env_freqs, nn_freqs, depth=0.8, edge_px=12)
#     gray10 = phase_to_gray10(phase)

#     # -- preview --
#     show_phase(phase)
#     show_gray10(gray10)
#     show_fft_preview(phase, amp)

#     # -- push after you’re happy --
#     PUSH = True
#     if PUSH:
#         from slm import SLM
#         slm = SLM(display_no=2, dll_path=r"dll\\x64\\SLMFunc.dll")
#         assert slm.open()
#         slm.push_uint16(gray10)
#         input("Pattern up. Press Enter to close…")
#         slm.close()


# force_offaxis_preview_push.py
import json, numpy as np, matplotlib.pyplot as plt

JSON = "slm_regions.json"
MODE = "binary"               # "tilt" or "binary"
EDGE_PX = 0                 # IMPORTANT: no taper on phase for this test
TILT_ENV = (6.0, 0.0)       # cycles per disc diameter (obvious shift)
TILT_NN  = (0.0, 6.0)

# Optional push
PUSH = True
DISPLAY_NO = 2
DLL_PATH   = r"dll\x64\SLMFunc.dll"

def disc_mask(H,W,cx,cy,r):
    yy, xx = np.mgrid[:H,:W]
    return (xx-cx)**2 + (yy-cy)**2 <= r*r

def disc_tilt_phase(H,W,cx,cy,r,fx_cpd,fy_cpd):
    yy, xx = np.mgrid[:H,:W]
    xloc = (xx - cx) / (2.0 * r)      # [-0.5,0.5] across diameter
    yloc = (yy - cy) / (2.0 * r)
    phi = (2*np.pi*(fx_cpd*xloc + fy_cpd*yloc))  # DO NOT multiply by window here
    out = np.zeros((H,W), np.float32)
    m = disc_mask(H,W,cx,cy,r)
    out[m] = np.mod(phi[m], 2*np.pi)  # pure ramp inside disc
    return out, m.astype(np.float32)

def disc_binary_grating(H,W,cx,cy,r,fx_cpd,fy_cpd):
    yy, xx = np.mgrid[:H,:W]
    xloc = (xx - cx) / (2.0 * r)
    yloc = (yy - cy) / (2.0 * r)
    arg = 2*np.pi*(fx_cpd*xloc + fy_cpd*yloc)
    phi = np.where(np.cos(arg) >= 0.0, 0.0, np.pi).astype(np.float32)  # 0/π
    out = np.zeros((H,W), np.float32)
    m = disc_mask(H,W,cx,cy,r)
    out[m] = phi[m]
    return out, m.astype(np.float32)

def phase_to_gray10(phase):
    return np.uint16((np.mod(phase, 2*np.pi) / (2*np.pi)) * 1023.0 + 0.5)

def show_fft_preview(phase, amp_win, log_eps=1e-8):
    field = amp_win * np.exp(1j*phase)
    U = np.fft.fftshift(np.fft.fft2(field))
    Ilog = np.log(np.abs(U)**2 + log_eps)
    plt.figure(figsize=(6,6)); plt.imshow(Ilog, origin='lower'); plt.title("Fourier preview (log)")
    plt.axis('off'); plt.show()

# ---- build pattern ----
p = json.load(open(JSON,"r"))
H = int(p.get("frame", {}).get("h", 1200))
W = int(p.get("frame", {}).get("w", 1920))
env = p["env"]; nn = p["nn"]

if MODE == "tilt":
    env_phi, env_win = disc_tilt_phase(H,W, env["xc"],env["yc"],env["r"], *TILT_ENV)
    nn_phi,  nn_win  = disc_tilt_phase(H,W, nn ["xc"],nn ["yc"],nn ["r"], *TILT_NN)
elif MODE == "binary":
    env_phi, env_win = disc_binary_grating(H,W, env["xc"],env["yc"],env["r"], *TILT_ENV)
    nn_phi,  nn_win  = disc_binary_grating(H,W, nn ["xc"],nn ["yc"],nn ["r"], *TILT_NN)
else:
    raise ValueError("MODE must be 'tilt' or 'binary'")

phase = (env_phi + nn_phi) % (2*np.pi)
amp   = np.clip(env_win + nn_win, 0, 1)

# ---- preview ----
plt.figure(figsize=(7,4))
plt.imshow(phase, cmap='twilight', origin='lower'); plt.title(f"Phase ({MODE})"); plt.axis('off'); plt.colorbar()
plt.show()
show_fft_preview(phase, amp)

# ---- push ----
if PUSH:
    from slm import SLM
    gray10 = phase_to_gray10(phase)
    slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH)
    assert slm.open(), "Failed to open SLM"
    ok = slm.push_uint16(gray10)
    print("Pushed:", ok)
    input("Look at the CCD: you should see two bright spots shifted off-axis in X (left disc) and Y (right disc). Press Enter to close…")
    slm.close()
