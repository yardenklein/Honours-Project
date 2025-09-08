import numpy as np
import csv
from scipy.ndimage import label

# ---------------------------
# Utility functions
# ---------------------------

def load_mask(csv_path):
    """Load mask CSV into numpy array, handling trailing commas and empty entries."""
    raw_lines = []
    with open(csv_path, "r") as f:
        for line in f:
            if line.strip():  # skip blank lines
                # Filter out empty strings caused by trailing commas
                parts = [p for p in line.strip().split(",") if p != ""]
                raw_lines.append(list(map(int, parts)))

    # Pad rows so they all have equal length
    max_len = max(len(row) for row in raw_lines)
    padded = [row + [0] * (max_len - len(row)) for row in raw_lines]

    return np.array(padded)



def save_mask(data, csv_path):
    """Save numpy array to CSV in the same format."""
    with open(csv_path, "w") as f:
        for row in data:
            f.write(",".join(map(str, row)) + "\n")


def get_slm2_mask(data, inside_val=1022):
    """Find the right-hand circle (SLM2) explicitly."""
    mask = (data == inside_val)
    
    # Label connected regions
    labeled, num_features = label(mask)
    
    if num_features < 2:
        raise ValueError("Could not find both SLM regions!")
    
    # Compute mean x position of each labeled region
    regions = []
    for i in range(1, num_features + 1):
        ys, xs = np.where(labeled == i)
        if len(xs) > 0:
            regions.append((np.mean(xs), i))  # (mean x, label id)
    
    # Pick region with largest mean-x (rightmost one)
    slm2_label = max(regions, key=lambda r: r[0])[1]
    slm2_mask = (labeled == slm2_label)
    
    return slm2_mask


# ---------------------------
# Grating functions
# ---------------------------

def blazed_grating(H, W, period=40, orientation="vertical"):
    """Generate a blazed grating with given period and orientation."""
    if orientation == "vertical":
        x = np.arange(W)
        phase = (2 * np.pi / period) * x
        pattern = ((phase % (2*np.pi)) / (2*np.pi) * 1023).astype(int)
        return np.tile(pattern, (H, 1))
    elif orientation == "horizontal":
        y = np.arange(H)
        phase = (2 * np.pi / period) * y[:, None]
        pattern = ((phase % (2*np.pi)) / (2*np.pi) * 1023).astype(int)
        return np.tile(pattern, (1, W))
    else:
        raise ValueError("Orientation must be 'vertical' or 'horizontal'")


def sinusoidal_grating(H, W, period=40, orientation="vertical"):
    """Generate a sinusoidal phase grating."""
    if orientation == "vertical":
        x = np.arange(W)
        phase = np.sin(2 * np.pi * x / period)
        pattern = ((phase + 1) / 2 * 1023).astype(int)
        return np.tile(pattern, (H, 1))
    elif orientation == "horizontal":
        y = np.arange(H)
        phase = np.sin(2 * np.pi * y / period)[:, None]
        pattern = ((phase + 1) / 2 * 1023).astype(int)
        return np.tile(pattern, (1, W))
    else:
        raise ValueError("Orientation must be 'vertical' or 'horizontal'")


# ---------------------------
# Main function
# ---------------------------

def apply_grating(csv_in, csv_out, grating_func, **kwargs):
    """Apply chosen grating function inside SLM2 region."""
    data = load_mask(csv_in)
    H, W = data.shape

    # Create grating
    grating = grating_func(H, W, **kwargs)

    # Mask for SLM2
    slm2_mask = get_slm2_mask(data)

    # Apply grating to SLM2 only
    new_data = data.copy()
    new_data[slm2_mask] = grating[slm2_mask]

    # Save
    save_mask(new_data, csv_out)


# ---------------------------
# Example usage
# ---------------------------

if __name__ == "__main__":
    input_csv = r"Generated SLM Patterns/SLM1_SLM2_combined.csv"
    output_csv = r"Generated SLM Patterns/SLM1_SLM2_with_blazed.csv"

    # Apply blazed grating on SLM2
    apply_grating(input_csv, output_csv, blazed_grating, period=25, orientation="vertical")

    # Apply sinusoidal grating on SLM2
    # apply_grating(input_csv, "SLM1_SLM2_with_sinusoidal.csv", sinusoidal_grating, period=50, orientation="horizontal")
