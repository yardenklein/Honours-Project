import matplotlib.pyplot as plt
import numpy as np

r"Generated SLM Patterns\phase_calibration.csv"


# Load CSV data (skip header if present)
data = np.loadtxt(r"Generated SLM Patterns\phase_calibration.csv", delimiter=",", skiprows=1)
# If your CSV has two columns: [phase, intensity]
intensity = data[:, 1]

plt.scatter([i for i in range(len(intensity))], intensity, label="Intensity")
plt.xlabel("Index")
plt.ylabel("Intensity")
plt.title("Regular Intensities from phase_calibration.csv")
plt.legend()
plt.show()