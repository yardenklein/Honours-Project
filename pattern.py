import numpy as np
import csv

W, H = 1920, 1200
grey_level = 1022 # Change this to any value between 0 (black) and 255 (white)

# Generate uniform grid
uniform_grid = np.full((H, W), grey_level, dtype=np.uint64)

# Save as CSV
with open(r"Generated SLM Patterns\uniform_1920x1200.csv", "w", newline="") as f:
    writer = csv.writer(f)
    for row in uniform_grid:
        writer.writerow(row.tolist())

print(f"Uniform grid saved as Generated SLM Patterns\\uniform_1920x1200.csv with grey level {grey_level}")

# W, H = 1920, 1200
# black_val = 220   # Set this to your desired "black" value (e.g., 0–1023 for SLM)
# white_val = 684  # Set this to your desired "white" value (e.g., 0–1023 for SLM)
# block_size = 200   # Size of each checker square in pixels

# # Generate checkerboard pattern
# rows = np.arange(H) // block_size
# cols = np.arange(W) // block_size
# checkerboard = (rows[:, None] + cols[None, :]) % 2
# checkerboard = np.where(checkerboard == 0, black_val, white_val)

# # Save as CSV
# with open(r"Generated SLM Patterns\checkerboard_1920x1200_fixed.csv", "w", newline="") as f:
#     writer = csv.writer(f)
#     for row in checkerboard:
#         writer.writerow(row.tolist())

# print(f"Checkerboard pattern saved as Generated SLM Patterns\\checkerboard_1920x1200.csv with black={black_val}, white={white_val}")