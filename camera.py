from pylablib.devices import Thorlabs
import numpy as np
import matplotlib.pyplot as plt
from slm import *
import csv

# Parameters
W, H = 1920, 1200
PUSH = True
DISPLAY_NO = 2
DLL_PATH   = r"dll\x64\SLMFunc.dll"
SWEEP_MIN = 0
SWEEP_MAX = 1023

# Camera setup
cam = Thorlabs.ThorlabsTLCamera(serial='21828')
cam.set_exposure(10e-3)
slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH)

intensities = []

cam.start_acquisition()

for val in range(SWEEP_MIN,SWEEP_MAX):
    assert slm.open(), "Failed to open SLM"
    print("Current Grey Scale Value: ", val)
    uniform_grid = np.full((H, W), val, dtype=np.uint16)
    slm.push_uint16(uniform_grid)
    #img = np.array(cam.grab(1)[0], dtype=np.float64)
    cam.wait_for_frame()
    img = cam.read_oldest_image().astype(np.float64)
    total_intensity = np.sum(img)

    #print(total_intensity)
    intensities.append(total_intensity)

cam.stop_acquisition()
cam.close()
slm.close()

plt.plot([i for i in range(SWEEP_MIN,SWEEP_MAX)],intensities)
plt.title("Grey Scale vs Intensity")
plt.xlabel("Grey Scale (10-bit)")
plt.ylabel("Intensity (?)")
plt.show()

#Mark and label min/max intensity points
# min_idx = np.argmin(intensities)
# max_idx = np.argmax(intensities)
# plt.scatter(min_idx + SWEEP_MIN, intensities[min_idx], color='red', label=f"Min ({intensities[min_idx]:.2f})")
# plt.scatter(max_idx + SWEEP_MIN, intensities[max_idx], color='green', label=f"Max ({intensities[max_idx]:.2f})")
# plt.legend()

#plt.show()

# print("MAX: ", max_idx)
# print("MIN: ", min_idx)



# Save intensity values to CSV
with open(r"Generated SLM Patterns\intensity_vs_greyscale_ND_1_EXP_10_with_light.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Grey Scale", "Intensity"])
    for gs, inten in zip(range(SWEEP_MIN, SWEEP_MAX), intensities):
        writer.writerow([gs, inten])
# TO DO: 

# need to add SLM code
# calibrate but show Haoran that the DC component is not blocked out completely...do I need to mess with the polarizers
# OR do I need to add 4f system + iris to block out the DC component

# # Optional push
# PUSH = True
# DISPLAY_NO = 2
# DLL_PATH   = r"dll\x64\SLMFunc.dll"

# # ---- push ----
# if PUSH:
#     from slm import SLM
#     slm = SLM(display_no=DISPLAY_NO, dll_path=DLL_PATH)
#     assert slm.open(), "Failed to open SLM"
#     ok = slm.push_uint16(gray10)
#     print("Pushed:", ok)
#     input("Look at the CCD: you should see two bright spots shifted off-axis in X (left disc) and Y (right disc). Press Enter to close…")
#     slm.close()
