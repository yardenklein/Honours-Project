# optical_gridworld.py

import numpy as np
import torch
import matplotlib.pyplot as plt
from gridworld import GridWorldEnv
import matplotlib.animation as animation
from matplotlib import gridspec

# ----------------------------------------------------------------
# 1) OPTICAL SIMULATION SETUP - Uses actual Santec SLM-200 Specs
# -----------------------------------------------------------------
wavelength = 632e-9        # 632 nm

Lx = 15.36e-3 #15.36mm
Ly = 9.60e-3  # 9.60 mm

# SLM res is 1920x1200
SLM_RES_X = 1920
SLM_RES_Y = 1200

k = 2 * np.pi / wavelength
f = 0.1   # focal length in meters (can change this - Ask Haoran)
dx = Lx / SLM_RES_X
dy = Ly / SLM_RES_Y

# coordinate grid for lenses
x = np.linspace(-Lx/2, Lx/2 - dx, SLM_RES_X)
y = np.linspace(-Ly/2, Ly/2 - dy, SLM_RES_Y)
X, Y = np.meshgrid(x, y)
r2 = X**2 + Y**2

# ideal thin lens phase (note that -1j is python standard for imaginary i)
lens = np.exp(-1j * (k / (2 * f)) * r2)


# def obs_to_grid(obs, size):
#     """
#     Accepts agent coordinates [row, col] and returns a grid with a 1 at that position.
#     """
#     grid = np.zeros((size, size))
#     row, col = int(obs[0]), int(obs[1])
#     grid[row, col] = 1.0
#     return grid

def obs_to_grid(obs, size):
    """
    Accepts an observation dict with keys 'agent', 'goal', 'obstacles'
    and returns a grid with:
      1.0 at agent position,
      2.0 at goal position,
     -1.0 at obstacle positions,
      0.0 elsewhere.
    """
    grid = np.zeros((size, size))
    agent_pos = obs["agent"]
    goal_pos = obs["goal"]
    obstacles = obs["obstacles"]

    grid[agent_pos[0], agent_pos[1]] = 1.0
    grid[goal_pos[0], goal_pos[1]] = 2.0

    for obs_pos in obstacles:
        grid[obs_pos[0], obs_pos[1]] = -1.0
    return grid

# # Test obs_to_grid with GridWorldEnv
# env = GridWorldEnv(render_mode=None, size=4)
# obs, info = env.reset()
# print("Raw observation from env:", obs)

# # If obs is a numpy array, convert to torch tensor for your function
# obs_tensor = torch.tensor(obs, dtype=torch.float)
# grid = obs_to_grid(obs_tensor, env.size)
# print("Grid from obs_to_grid:\n", grid)


def encode_grid_to_phase(grid, slm_res_x, slm_res_y):
    """
    Upsample the low-res grid into an slm_res_y×slm_res_x phase map.
    Pads with zeros if slm_res_x or slm_res_y are not exact multiples.
    """
    n = grid.shape[0]
    block_x = slm_res_x // n
    block_y = slm_res_y // n
    # upsample by kronecker
    phase_small = np.kron(grid, np.ones((block_y, block_x)))
    # map to [0,2π]
    phase_small *=  np.pi # Testing with pi instead of 2pi for no wrap around effect

    # pad to full resolution (zeros = free‐space phase)
    pad_rows = slm_res_y - phase_small.shape[0]
    pad_cols = slm_res_x - phase_small.shape[1]
    phase_full = np.pad(
        phase_small,
        ((0, pad_rows), (0, pad_cols)),
        mode="constant",
        constant_values=0.0
    )
    return phase_full

def generate_policy_phase_mask(obs, nn):
    #device = next(nn.parameters()).device  # Get model's device
    #obs = obs.to(device)  # Move obs to same device as model
 
    # obs should be a torch tensor on the correct device
    #print(obs)
    phase_flat = nn(obs)
    phase_mask = phase_flat.view(SLM_RES_Y, SLM_RES_X)
    phase_mask = 2 * torch.pi * torch.sigmoid(phase_mask)
    return phase_mask  # keep as torch tensor for autograd

def optical_policy(obs, env_size, slm2_nn, torch_mode=True):
    # Determine the device from the model
    device = next(slm2_nn.parameters()).device

    # 1) Encode state -> phase map (ensure on same device)
    #grid = obs_to_grid(obs.detach().cpu().numpy(), env_size)
    grid = obs_to_grid(obs, env_size)
    phi_env_np = encode_grid_to_phase(grid, SLM_RES_X, SLM_RES_Y)
    phi_env = torch.tensor(phi_env_np, dtype=torch.float, device=device)

    # 2) SLM1 modulation
    E0 = torch.ones((SLM_RES_Y, SLM_RES_X), dtype=torch.cfloat, device=device)
    E1 = E0 * torch.exp(1j * phi_env)

    # 3) lens1 + Fourier
    lens_torch = torch.tensor(lens, dtype=torch.cfloat, device=device)
    E1_lens = E1 * lens_torch
    E2 = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(E1_lens))) * dx**2

    # 4) SLM2 (policy) + lens2 + Fourier
    obs = obs.to(device)  # ensure obs is on same device before use
    phi_pol = generate_policy_phase_mask(obs, slm2_nn)
    E3 = E2 * torch.exp(1j * phi_pol)
    E3_lens = E3 * lens_torch
    E_out = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(E3_lens))) * dx**2

    # 5) intensity
    I_out = torch.abs(E_out) ** 2

    # # 6) four-region sampling
    # mid_x = SLM_RES_X // 2
    # mid_y = SLM_RES_Y // 2
    # bw_x = 50
    # bw_y = 50
    # up    = I_out[:mid_y,    mid_x-bw_x:mid_x+bw_x].sum()
    # down  = I_out[mid_y:,    mid_x-bw_x:mid_x+bw_x].sum()
    # left  = I_out[mid_y-bw_y:mid_y+bw_y, :mid_x].sum()
    # right = I_out[mid_y-bw_y:mid_y+bw_y, mid_x:].sum()
    # probs = torch.stack([up, down, left, right]).float()

    # # 6) four square-region sampling (Ozcan-style)
    # bw = 100  # box width and height in pixels (adjust as needed)
    # cx = SLM_RES_X // 4
    # cy = SLM_RES_Y // 4

    # # region centers (4 quadrants, compact boxes)
    # centers = {
    #     "Up":    (SLM_RES_Y // 4,     SLM_RES_X // 2),
    #     "Down":  (3 * SLM_RES_Y // 4, SLM_RES_X // 2),
    #     "Left":  (SLM_RES_Y // 2,     SLM_RES_X // 4),
    #     "Right": (SLM_RES_Y // 2,     3 * SLM_RES_X // 4),
    # }

    # # Extract square intensity regions
    # def extract_box(I, cy, cx, bw):
    #     y0, y1 = cy - bw // 2, cy + bw // 2
    #     x0, x1 = cx - bw // 2, cx + bw // 2
    #     return I[y0:y1, x0:x1].sum()

    # # Sample the intensities in each box
    # up    = extract_box(I_out, *centers["Up"], bw)
    # down  = extract_box(I_out, *centers["Down"], bw)
    # left  = extract_box(I_out, *centers["Left"], bw)
    # right = extract_box(I_out, *centers["Right"], bw)

    # probs = torch.stack([up, down, left, right]).float()
    # 6) Symmetrical, non-touching square regions (with margins)
    # 6) Cleanly centered symmetrical square regions
    box_size = 260
    gap = 260
    cx = SLM_RES_X // 2
    cy = SLM_RES_Y // 2

    # Dictionary of region bounding boxes: (y0, y1, x0, x1)
    regions = {
        "Up":    (cy - gap - box_size, cy - gap,         cx - box_size // 2, cx + box_size // 2),
        "Down":  (cy + gap,            cy + gap + box_size, cx - box_size // 2, cx + box_size // 2),
        "Left":  (cy - box_size // 2,  cy + box_size // 2,  cx - gap - box_size, cx - gap),
        "Right": (cy - box_size // 2,  cy + box_size // 2,  cx + gap,           cx + gap + box_size),
    }

    # Sample the intensities in each region
    up    = I_out[regions["Up"][0]:regions["Up"][1], regions["Up"][2]:regions["Up"][3]].sum()
    down  = I_out[regions["Down"][0]:regions["Down"][1], regions["Down"][2]:regions["Down"][3]].sum()
    left  = I_out[regions["Left"][0]:regions["Left"][1], regions["Left"][2]:regions["Left"][3]].sum()
    right = I_out[regions["Right"][0]:regions["Right"][1], regions["Right"][2]:regions["Right"][3]].sum()

    probs = torch.stack([up, down, left, right]).float()

    # Normalize probabilities
    if probs.sum() > 0:
        probs = probs / probs.sum()
    else:
        probs = torch.ones(4, device=device) / 4

    if torch_mode:
        return probs, I_out
    else:
        return probs.detach().cpu().numpy(), I_out.detach().cpu().numpy()
    
# Below is hekper function for angular spectrum propagation 

def angular_spectrum_propagate(E_in, dx, dy, wavelength, z):
    """
    Angular spectrum propagation for a complex field E_in.
    E_in: torch.complex64 [H, W]
    dx, dy: pixel size (meters)
    wavelength: wavelength (meters)
    z: propagation distance (meters)
    Returns: propagated field (torch.complex64 [H, W])
    """

    H, W = E_in.shape
    device = E_in.device

    # wave number
    k = 2*np.pi / wavelength

    # calc spatial frequency grids
    fx = torch.fft.fftfreq(W, d=dx).to(device)
    fy = torch.fft.fftfreq(H, d=dy).to(device)
    FX, FY = torch.meshgrid(fx, fy, indexing='xy')

    FX = FX.to(device)
    FY = FY.to(device)

    # now calculate the transfer function 
    sqrt_arg = 1 - (wavelength*FX)**2 - (wavelength*FY)**2
    sqrt_arg = torch.clamp(sqrt_arg, min=0)

    # Transfer function H(fx,fy)
    H_f = torch.exp(1j * k * z * torch.sqrt(sqrt_arg))
    
    # Fourier transform on input to convert to frequency domain
    E_in_ft = torch.fft.fft2(E_in)

    # Inverse fourier transform on E_in 
    E_out = torch.fft.ifft2(E_in_ft * H_f)

    return E_out

def optical_policy_asm(obs, env_size, slm2_nn, z=0.525, torch_mode=True):
    # Determine the device from the model
    device = next(slm2_nn.parameters()).device

    # 1) Encode state -> phase map (ensure on same device)
    #grid = obs_to_grid(obs.detach().cpu().numpy(), env_size)
    grid = obs_to_grid(obs, env_size)
    phi_env_np = encode_grid_to_phase(grid, SLM_RES_X, SLM_RES_Y)
    phi_env = torch.tensor(phi_env_np, dtype=torch.float, device=device)

    # 2) SLM1 modulation
    E0 = torch.ones((SLM_RES_Y, SLM_RES_X), dtype=torch.cfloat, device=device)
    E1 = E0 * torch.exp(1j * phi_env)

    # 3) Free-space propagation from SLM1 to SLM2 (ASM)
    z1 = z
    E2 = angular_spectrum_propagate(E1, dx, dy, wavelength, z1)

    # 4) SLM2 (policy) 
    #obs = obs.to(device)  # ensure obs is on same device before use
    obs_vec = torch.tensor(
    list(obs["agent"]) + list(obs["goal"]) + [item for pos in obs["obstacles"] for item in pos],
    dtype=torch.float, device=device
        )
    phi_pol = generate_policy_phase_mask(obs_vec, slm2_nn)
    E3 = E2*torch.exp(1j*phi_pol)

    # 5) Lens before CCD(Fourier transform)
    # Need to take out lens function and only use E3
    lens_torch = torch.tensor(lens, dtype=torch.cfloat, device=device)
    E3_lens = E3 * lens_torch
    E_out = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(E3_lens))) * dx**2

    # 6) intensity
    I_out = torch.abs(E_out) ** 2

    # 7) Cleanly centered symmetrical square regions
    box_size = 260
    gap = 260
    cx = SLM_RES_X // 2
    cy = SLM_RES_Y // 2

    # Dictionary of region bounding boxes: (y0, y1, x0, x1)
    regions = {
        "Up":    (cy - gap - box_size, cy - gap,         cx - box_size // 2, cx + box_size // 2),
        "Down":  (cy + gap,            cy + gap + box_size, cx - box_size // 2, cx + box_size // 2),
        "Left":  (cy - box_size // 2,  cy + box_size // 2,  cx - gap - box_size, cx - gap),
        "Right": (cy - box_size // 2,  cy + box_size // 2,  cx + gap,           cx + gap + box_size),
    }

    # Sample the intensities in each region
    up    = I_out[regions["Up"][0]:regions["Up"][1], regions["Up"][2]:regions["Up"][3]].sum()
    down  = I_out[regions["Down"][0]:regions["Down"][1], regions["Down"][2]:regions["Down"][3]].sum()
    left  = I_out[regions["Left"][0]:regions["Left"][1], regions["Left"][2]:regions["Left"][3]].sum()
    right = I_out[regions["Right"][0]:regions["Right"][1], regions["Right"][2]:regions["Right"][3]].sum()

    probs = torch.stack([up, down, left, right]).float()

    # Normalize probabilities
    if probs.sum() > 0:
        probs = probs / probs.sum()
    else:
        probs = torch.ones(4, device=device) / 4

    if torch_mode:
        return probs, I_out
    else:
        return probs.detach().cpu().numpy(), I_out.detach().cpu().numpy()


#----------------------------------------------
# TRAINING LOOP FOR OPTICAL AND DIGITAL SETUP
#----------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# env setup
env = GridWorldEnv(render_mode=None, size=6)

# Visualize the grid at the start of training
obs = env.reset()[0]
grid = obs_to_grid(obs, env.size)

plt.figure(figsize=(5, 5))
plt.imshow(grid, cmap='bwr', vmin=-1, vmax=2)
plt.title("Grid at Start of Training")
plt.colorbar(label="Cell Value")
for y in range(grid.shape[0]):
    for x in range(grid.shape[1]):
        val = grid[y, x]
        if val == 1.0:
            plt.text(x, y, "A", ha='center', va='center', color='black', fontsize=14, fontweight='bold')
        elif val == 2.0:
            plt.text(x, y, "G", ha='center', va='center', color='black', fontsize=14, fontweight='bold')
        elif val == -1.0:
            plt.text(x, y, "X", ha='center', va='center', color='black', fontsize=14)
plt.xticks(range(grid.shape[1]))
plt.yticks(range(grid.shape[0]))
plt.gca().invert_yaxis()
plt.show()

# optical REINFORCE network

# Change input eventually to this env.observation_space.shape[0]
slm2_nn = torch.nn.Sequential(
    torch.nn.Linear(10, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, SLM_RES_X * SLM_RES_Y),
).to(device)
slm2_optim = torch.optim.Adam(slm2_nn.parameters(), lr=1e-3)

max_steps = 50_000
max_ep_steps = 40
max_eps = 800
step, ep_num = 0, 0
gamma = 0.99

losses_over_time = []

env.episode_number = ep_num

all_time_rewards = []

while env.episode_number < max_eps:
    env.episode_number = ep_num
    #obs = torch.tensor(env.reset()[0], dtype=torch.float, device=device)
    obs = env.reset()[0]
    done = False
    States, Actions, Rewards = [], [], []
    ep_steps = 0

    while not done and ep_steps < max_ep_steps:
        # Use optical policy for action selection
        probs, _ = optical_policy_asm(obs, env.size, slm2_nn, torch_mode=True)  # Pass slm2_nn to optical_policy
        dist = torch.distributions.Categorical(probs=probs)
        a = dist.sample().item()

        obs2, r, done, _, _ = env.step(a)
        #States.append(obs.clone())
        States.append(obs.copy())
        Actions.append(torch.tensor(a, dtype=torch.long, device=device))
        Rewards.append(torch.tensor(r, dtype=torch.float, device=device))

        #obs = torch.tensor(obs2, dtype=torch.float, device=device)
        obs = obs2
        step += 1
        ep_steps += 1

    # compute returns
    returns = []
    for t in range(len(Rewards)):
        G = torch.tensor(0.0, device=device)
        for k in range(len(Rewards) - t):
            G += (gamma ** k) * Rewards[t + k]
        returns.append(G)

    # update optical policy (SLM2)
    baseline = torch.stack(returns).mean()
    for S, A, G in zip(States, Actions, returns):
        probs, _ = optical_policy_asm(S, env.size, slm2_nn)
        dist = torch.distributions.Categorical(probs=probs)
        entropy = dist.entropy()
        loss = -dist.log_prob(A) * (G - baseline) - 0.01 * entropy

        slm2_optim.zero_grad()
        loss.backward()
        slm2_optim.step()

    losses_over_time.append(loss.item())
    print("Probs min/max:", probs.min().item(), probs.max().item())
    print(f"Episode {ep_num}, total reward: {sum([r.item() for r in Rewards])}, Loss: {loss.item():.4f}")

    all_time_rewards.append(sum([r.item() for r in Rewards]))

    ep_num += 1

torch.save(slm2_nn.state_dict(), "slm2_policy_weights_asm_z_0525_size_6_obstacles.pth")


fig, axs = plt.subplots(1, 2, figsize=(16, 5))

# Left panel: Loss curve
axs[0].plot(losses_over_time, label='Loss', color='tab:blue')
axs[0].set_xlabel('Episode')
axs[0].set_ylabel('Loss')
axs[0].set_title('Loss over Time')
axs[0].grid(True)
axs[0].legend()

# Right panel: Reward curve
axs[1].plot(all_time_rewards, label='Reward', color='tab:green')
axs[1].set_xlabel('Episode')
axs[1].set_ylabel('Total Reward')
axs[1].set_title('Episode Rewards over Time')
axs[1].grid(True)
axs[1].legend()

plt.tight_layout()
plt.show()


# Set up environment again
#env = GridWorldEnv(render_mode=None, size=3)
slm2_nn.eval()  # switch to inference mode

# Load saved weights if needed
slm2_nn.load_state_dict(torch.load("slm2_policy_weights_asm_z_0525_size_6_obstacles.pth"))

frames = []

for _ in range(1):  # run 5 inference episodes
    #obs = torch.tensor(env.reset()[0], dtype=torch.float, device=device)
    obs = env.reset()[0]
    done = False
    episode_data = []

    # First step: generate initial policy output
    probs, I_out = optical_policy_asm(obs, env.size, slm2_nn, torch_mode=True)
    action = torch.argmax(probs).item()
    episode_data.append((env.render(mode="rgb_array"), I_out.cpu().detach().numpy(), probs.cpu().detach().numpy(), action))

    while not done:
        probs, I_out = optical_policy_asm(obs, env.size, slm2_nn, torch_mode=True)
        action = torch.argmax(probs).item()

        # Save frame data BEFORE taking the step
        episode_data.append((env.render(mode="rgb_array"), I_out.cpu().detach().numpy(), probs.cpu().detach().numpy(), action))

        obs2, r, done, _, _ = env.step(action)
        #obs = torch.tensor(obs2, dtype=torch.float, device=device)
        obs = obs2

    # Save final state (after reaching goal) with a black intensity map
    black_map = np.zeros_like(I_out.cpu().detach().numpy())
    episode_data.append((env.render(mode="rgb_array"), black_map, None, None))

    frames.extend(episode_data)

fig = plt.figure(figsize=(12, 4))
gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1])

def update(i):
    plt.clf()
    grid_img, I_out, probs, action = frames[i]

    ax1 = plt.subplot(gs[0])
    ax1.imshow(grid_img)
    ax1.set_title("GridWorld")

    # ax2 = plt.subplot(gs[1])
    # ax2.imshow(I_out, cmap="inferno")  # now handles both real and black maps
    # ax2.set_title("Optical Intensity Map")

    # ax2 plot of the 4 cleanly separated regions
    ax2 = plt.subplot(gs[1])
    ax2.imshow(I_out, cmap="inferno")
    ax2.set_title("Optical Intensity Map")

    # Correct region parameters
    box_size = 260
    gap = 260
    cx = 1920 // 2
    cy = 1200 // 2

    # Region coordinates: (top-left x, top-left y)
    region_coords = {
        0: (cx - box_size // 2, cy - gap - box_size),            # Up
        1: (cx + gap,           cy - box_size // 2),             # Right
        2: (cx - box_size // 2, cy + gap),                       # Down
        3: (cx - gap - box_size, cy - box_size // 2),            # Left
    }
    labels = ["Left", "Up", "Right", "Down"]

    # Draw labeled dashed boxes
    for i in range(4):
        x, y = region_coords[i]
        rect = plt.Rectangle((x, y), box_size, box_size,
                            linewidth=1.5, edgecolor='red', facecolor='none', linestyle='--')
        ax2.add_patch(rect)
        ax2.text(x + box_size // 2, y + box_size // 2, labels[i],
                color='white', ha='center', va='center', fontsize=8, weight='bold')

    ax3 = plt.subplot(gs[2])
    if probs is not None:
        bar_colors = ["red" if i == action else "steelblue" for i in range(4)]
        ax3.bar(["Up", "Right", "Down", "Left"], probs, color=bar_colors)
        ax3.set_ylim(0, 1)
    ax3.set_title("Action Probabilities")

    plt.tight_layout()

ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=300)
#ani.save("slm2_policy_weights_asm_z_0525_size_6.gif", writer='pillow', fps=3)
plt.show()

# 0.525

# -----------------------------
# 4) OPTICAL INFERENCE + DISPLAY
# -----------------------------
# print("\n=== Running 5 inference episodes with OPTICAL policy ===")
# plt.ion()
# fig, ax = plt.subplots(figsize=(5,5))
# im = ax.imshow(np.zeros((SLM_RES_Y, SLM_RES_X)), cmap='inferno')
# ax.set_title("CCD Intensity")
# plt.show()

# for e in range(5):
#     obs = torch.tensor(env.reset()[0], dtype=torch.float, device=device)
#     done, total_r = False, 0

#     while not done:
#         probs, I = optical_policy(obs, env.size, slm2_nn)  # <-- Pass slm2_nn here
#         action = int(np.argmax(probs))

#         # update display
#         im.set_data(I)
#         ax.set_xlabel(f"Action → {['↑','↓','←','→'][action]}")
#         fig.canvas.draw(); plt.pause(0.1)

#         obs2, r, done, _, _ = env.step(action)
#         obs = torch.tensor(obs2, dtype=torch.float, device=device)
#         total_r += r

#     print(f"Episode {e+1}, reward: {total_r}")

# plt.ioff()
# plt.show()



######################################

# OLD CODE #

#######################################

# --- Test encode_grid_to_phase with custom environment ---
# grid = np.zeros((3, 3))
# grid[0, 0] = 1.0
# print(grid)
# phase_map = encode_grid_to_phase(grid, SLM_RES_X, SLM_RES_Y)
# plt.imshow(phase_map, cmap='twilight', vmin=0, vmax=2*np.pi)
# print("Unique phase values:", np.unique(phase_map))
# plt.colorbar()
# plt.show()

# env = GridWorldEnv(render_mode=None, size=3)
# obs, info = env.reset()
# print(obs)
# grid = obs_to_grid(obs, env.size)

# phase_map = encode_grid_to_phase(grid, SLM_RES_X, SLM_RES_Y)
# print("Phase map shape:", phase_map.shape)
# print("Max phase value (should be 2π):", np.max(phase_map))
# print("Min phase value (should be 0):", np.min(phase_map))

# print("Grid:\n", grid)
# print("Sum of phase map:", np.sum(phase_map))

# # visualize the phase map
# import matplotlib.pyplot as plt
# plt.imshow(phase_map, cmap='twilight', vmin=0, vmax=2*np.pi)
# plt.colorbar(label='Phase (radians)')
# plt.title("Phase map from encode_grid_to_phase (custom env)")
# plt.show()


# def generate_policy_phase_mask():
#     """
#     Dummy policy: a smooth Gaussian phase mask.
#     Later replace with your learned pattern.
#     """
#     sigma = 2e-3
#     gauss = np.exp(- (X**2 + Y**2) / (2 * sigma**2))
#     return 2 * np.pi * gauss

# # Test generate_policy_phase_mask
# phase_mask = generate_policy_phase_mask()
# print("Phase mask shape:", phase_mask.shape)
# print("Max phase value:", np.max(phase_mask))
# print("Min phase value:", np.min(phase_mask))

# import matplotlib.pyplot as plt
# plt.imshow(phase_mask, cmap='twilight', vmin=0, vmax=2*np.pi)
# plt.colorbar(label='Phase (radians)')
# plt.title("Generated Gaussian Policy Phase Mask")
# plt.show()


# def optical_policy(obs, env_size):
#     """
#     Simulate the 4f system and return:
#       - probs: length‐4 action probabilities [up,down,left,right]
#       - I_out: the full CCD intensity map (for display)
#     """
#     # 1) encode state -> phase
#     grid = obs_to_grid(obs, env_size)
#     phi_env = encode_grid_to_phase(grid, SLM_RES_X, SLM_RES_Y)

#     # 2) SLM1 modulation
#     E0 = np.ones((SLM_RES_Y, SLM_RES_X), dtype=complex)
#     E1 = E0 * np.exp(1j * phi_env)

#     # 3) lens1 + Fourier
#     E1_lens = E1 * lens
#     E2 = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(E1_lens))) * dx**2

#     # 4) SLM2 (policy) + lens2 + Fourier
#     phi_pol = generate_policy_phase_mask()
#     E3 = E2 * np.exp(1j * phi_pol)
#     E3_lens = E3 * lens
#     E_out = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(E3_lens))) * dx**2

#     # 5) intensity
#     I_out = np.abs(E_out) ** 2

#     # 6) sum four regions
#     mid_x = SLM_RES_X // 2
#     mid_y = SLM_RES_Y // 2
#     bw_x = 50  # half‐bandwidth for central strip (x)
#     bw_y = 50  # half‐bandwidth for central strip (y)

#     up    = I_out[:mid_y,    mid_x-bw_x:mid_x+bw_x].sum()
#     down  = I_out[mid_y:,    mid_x-bw_x:mid_x+bw_x].sum()
#     left  = I_out[mid_y-bw_y:mid_y+bw_y, :mid_x].sum()
#     right = I_out[mid_y-bw_y:mid_y+bw_y, mid_x:].sum()

#     probs = np.array([up, down, left, right], dtype=float)
#     if probs.sum() > 0:
#         probs /= probs.sum()
#     else:
#         probs = np.ones(4) / 4
#     return probs, I_out


# # Test optical_policy with agent at center
# env = GridWorldEnv(render_mode=None, size=3)
# obs, info = env.reset()
# print("Observation:", obs)
# probs, I_out = optical_policy(obs, env.size)
# print("Action probabilities [up, down, left, right]:", probs)
# print("Intensity map shape:", I_out.shape)

# print("Up:", I_out[:SLM_RES_Y//2, SLM_RES_X//2-50:SLM_RES_X//2+50].sum())
# print("Down:", I_out[SLM_RES_Y//2:, SLM_RES_X//2-50:SLM_RES_X//2+50].sum())
# print("Left:", I_out[SLM_RES_Y//2-50:SLM_RES_Y//2+50, :SLM_RES_X//2].sum())
# print("Right:", I_out[SLM_RES_Y//2-50:SLM_RES_Y//2+50, SLM_RES_X//2:].sum())

# import matplotlib.pyplot as plt
# plt.imshow(I_out, cmap='inferno')
# plt.colorbar(label='CCD Intensity')
# plt.axhline(SLM_RES_Y // 2, color='white', linestyle='--')
# plt.axvline(SLM_RES_X // 2, color='white', linestyle='--')
# plt.title("Optical Policy Output Intensity")

# plt.text(SLM_RES_X // 2, 30, "Up", color='white', ha='center', va='top', fontsize=14, fontweight='bold')
# plt.text(SLM_RES_X // 2, SLM_RES_Y - 30, "Down", color='white', ha='center', va='bottom', fontsize=14, fontweight='bold')
# plt.text(30, SLM_RES_Y // 2, "Left", color='white', ha='left', va='center', fontsize=14, fontweight='bold')
# plt.text(SLM_RES_X - 30, SLM_RES_Y // 2, "Right", color='white', ha='right', va='center', fontsize=14, fontweight='bold')

# plt.show()


# ------------------------------
# 2) ENVIRONMENT & NETWORK
# -----------------------------
# env = GridWorldEnv(render_mode=None, size=3)

# # digital REINFORCE network
# nn = torch.nn.Sequential(
#     torch.nn.Linear(env.observation_space.shape[0], 64),
#     torch.nn.ReLU(),
#     torch.nn.Linear(64, env.action_space.n),
#     torch.nn.Softmax(dim=-1),
# )
# optim = torch.optim.Adam(nn.parameters(), lr=1e-3)

# ---------------------------------------
# 3) DIGITAL TRAINING - JUST FOR TESTING
# ---------------------------------------
# max_steps = 50_000
# max_ep_steps = 20
# step, ep_num = 0, 0
# gamma = 0.99

# while step < max_steps:
#     env.episode_number = ep_num
#     obs = torch.tensor(env.reset()[0], dtype=torch.float)
#     done = False
#     States, Actions, Rewards = [], [], []
#     ep_steps = 0

#     while not done and ep_steps < max_ep_steps:
#         probs = nn(obs)
#         dist = torch.distributions.Categorical(probs=probs)
#         a = dist.sample().item()

#         obs2, r, done, _, _ = env.step(a)
#         States.append(obs), Actions.append(torch.tensor(a)), Rewards.append(r)

#         obs = torch.tensor(obs2, dtype=torch.float)
#         step += 1
#         ep_steps += 1

#         print(f"Step {ep_steps}: Agent position {obs2}, Action {a}, Reward {r}")

#     # compute returns
#     returns = []
#     for t in range(len(Rewards)):
#         G = sum((gamma**k)*Rewards[t+k] for k in range(len(Rewards)-t))
#         returns.append(G)

#     # update policy
#     for S, A, G in zip(States, Actions, returns):
#         dist = torch.distributions.Categorical(nn(S))
#         loss = -dist.log_prob(A) * G
#         optim.zero_grad(); loss.backward(); optim.step()

#     ep_num += 1

# Updated fuctions just for testing