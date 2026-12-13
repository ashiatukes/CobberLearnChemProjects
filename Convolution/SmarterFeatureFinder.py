
import numpy as np
from scipy.signal import convolve2d
import matplotlib.pyplot as plt
from pathlib import Path

# Output folder
output = Path(__file__).resolve().parent

# Create a 5 x 5 binary image
image = np.array([
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [1, 1, 1, 1, 1],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0]
])

# Horizontal edge detector
horizontal = np.array([
    [1, 1, 1],
    [0, 0, 0],
    [-1, -1, -1]
])

# Vertical edge detector
vertical = horizontal.T

# Diagonal edge detector
diagonal = np.array([
    [0, 1, 1],
    [-1, 0, 1],
    [-1, -1, 0]
])

# Apply convolution with padding
horizontal_map = convolve2d(
    image, horizontal, mode="same"
)

vertical_map = convolve2d(
    image, vertical, mode="same"
)

diagonal_map = convolve2d(
    image, diagonal, mode="same"
)

# Apply ReLU
relu_map = np.maximum(0, horizontal_map)

# Print numerical results
print("Original Image:")
print(image)

print("\nHorizontal Feature Map:")
print(horizontal_map)

print("\nVertical Feature Map:")
print(vertical_map)

print("\nDiagonal Feature Map:")
print(diagonal_map)

print("\nHorizontal Feature Map After ReLU:")
print(relu_map)

print("\nHighest Horizontal Activation:",
      np.max(horizontal_map))

print("Lowest Horizontal Activation:",
      np.min(horizontal_map))

# Visualize results
fig, axes = plt.subplots(1, 5, figsize=(18, 4))

maps = [
    image,
    horizontal_map,
    vertical_map,
    diagonal_map,
    relu_map
]

titles = [
    "Original Image",
    "Horizontal Filter",
    "Vertical Filter",
    "Diagonal Filter",
    "Horizontal ReLU"
]

for ax, data, title in zip(axes, maps, titles):
    im = ax.imshow(data, cmap="viridis")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

fig.tight_layout()

# Save the visualization
fig.savefig(
    output / "Smarter_Feature_Finder.png",
    dpi=300
)

plt.show()
