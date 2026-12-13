
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate2d
from pathlib import Path

output = Path(__file__).resolve().parent

# Create digitized molecular structures
propane = np.zeros((10, 10))
propane[5, 2:9] = 1

isobutane = propane.copy()
isobutane[2:5, 5] = 1

neopentane = isobutane.copy()
neopentane[6:9, 5] = 1

molecules = {
    "Propane": propane,
    "Isobutane": isobutane,
    "Neopentane": neopentane
}

# Create the four filters
horizontal = np.array([
    [1, 2, 1],
    [0, 0, 0],
    [-1, -2, -1]
])

vertical = np.array([
    [1, 0, -1],
    [2, 0, -2],
    [1, 0, -1]
])

diagonal = np.array([
    [-1, -1, 2],
    [-1, 2, -1],
    [2, -1, -1]
])

junction = np.array([
    [-1, -1, -1],
    [-1, 8, -1],
    [-1, -1, -1]
])

filters = {
    "Horizontal": horizontal,
    "Vertical": vertical,
    "Diagonal": diagonal,
    "Junction": junction
}

# Convolution and ReLU activation
def apply_filter(image, kernel):
    raw_map = correlate2d(
        image, kernel,
        mode="same",
        boundary="fill",
        fillvalue=0
    )
    return np.maximum(0, raw_map)

# Part A: First-layer feature detection
for molecule_name, image in molecules.items():

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    for ax, (filter_name, kernel) in zip(
            axes, filters.items()):

        feature_map = apply_filter(image, kernel)

        print(f"\n{molecule_name} - {filter_name}")
        print(feature_map)
        print("Maximum activation:", feature_map.max())

        heatmap = ax.imshow(feature_map, cmap="viridis")
        ax.set_title(filter_name)
        fig.colorbar(heatmap, ax=ax, fraction=0.046)

        # Save individual heatmaps
        plt.imsave(
            output / f"{molecule_name}_{filter_name}.png",
            feature_map,
            cmap="viridis"
        )

    fig.suptitle(f"{molecule_name}: Feature Detection")
    fig.tight_layout()

    fig.savefig(
        output / f"{molecule_name}_All_Filters.png",
        dpi=300
    )

# Part B: Hierarchical feature detection
horizontal_first = apply_filter(isobutane, horizontal)
corner_map = apply_filter(horizontal_first, vertical)

vertical_first = apply_filter(isobutane, vertical)
reverse_map = apply_filter(vertical_first, horizontal)

print("\nHorizontal followed by Vertical:")
print(corner_map)

print("\nVertical followed by Horizontal:")
print(reverse_map)

print("\nAre the results identical?")
print(np.array_equal(corner_map, reverse_map))

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(corner_map, cmap="viridis")
axes[0].set_title("Horizontal then Vertical")

axes[1].imshow(reverse_map, cmap="viridis")
axes[1].set_title("Vertical then Horizontal")

fig.tight_layout()
fig.savefig(output / "Corner_Detection.png", dpi=300)

plt.show()
