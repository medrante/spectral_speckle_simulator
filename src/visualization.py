import matplotlib.pyplot as plt
import numpy as np

def plot_cube(cube, filters, path):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), constrained_layout=True)
    for ax, image, (_, band) in zip(axes.flat, cube, filters.iterrows()):
        ax.imshow(image, origin='lower', cmap='gray', vmin=0, vmax=np.max(image))
        ax.set_title(f"{band['band']} | {band['wavelength_um']*1000:.0f} nm")
        ax.axis('off')
    fig.suptitle('Diffraction-limited images (independent display scaling)')
    fig.savefig(path, dpi=160)
    plt.close(fig)
