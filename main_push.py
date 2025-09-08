import numpy as np
from regions import RegionManager
from slm import SLM

# Panel size 
SLM_W, SLM_H = 1920, 1200

# 0) load regions
rm = RegionManager(SLM_W, SLM_H, "slm_regions.json")

# 1) build per-region phases (radians in [0, 2pi))
def demo_phase(h, w):
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    X, Y = np.meshgrid(x, y)
    return (np.mod(np.arctan2(Y, X) + np.hypot(X, Y)*np.pi, 2*np.pi)).astype(np.float32)

env_phase = demo_phase(*rm.env_box_shape())
nn_phase  = demo_phase(*rm.nn_box_shape())

# 2) compose full-frame (float radians)
full = rm.blank_frame(np.float32)
full = rm.embed_env(full, env_phase)
full = rm.embed_nn(full,  nn_phase)

# 3) map radians 
gray10 = np.uint16((np.mod(full, 2*np.pi) / (2*np.pi)) * 1023.0 + 0.5)

# 4) send
slm = SLM(display_no=2)   
assert slm.open(), "Failed to open SLM display"
ok = slm.push_uint16(gray10)   
slm.close()
print("Pushed:", ok)
