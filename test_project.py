
# import numpy as np
# import matplotlib.pyplot as plt

# from src.config import SimulationConfig
# from src.optics import build_optical_system
# from src.photometry import (
#     BANDS,
#     load_bands,
#     load_catalog,
#     get_star,
#     get_source_powers
# )
# from src.atmosphere import (
#     create_atmosphere,
#     evolve_atmosphere,
#     get_atmospheric_phase
# )
# from src.propagation import (
#     create_propagator,
#     generate_multispectral_cube
# )


# config = SimulationConfig(
#     enable_turbulence=True
# )

# pupil, aperture, focal = build_optical_system(config)

# wavelengths = load_bands()
# catalog = load_catalog()

# star_a = get_star(catalog, config.star_a_id)
# star_b = get_star(catalog, config.star_b_id)

# power_a, power_b = get_source_powers(star_a, star_b)

# propagator = create_propagator(pupil, focal)

# atmosphere = create_atmosphere(config, pupil)

# evolve_atmosphere(atmosphere, 0.0)

# print("Fried parameter:", config.fried_parameter)

# # Generate diffraction-limited baseline
# clean_cube = generate_multispectral_cube(
#     config,
#     pupil,
#     aperture,
#     focal,
#     wavelengths,
#     power_a,
#     power_b,
#     propagator=propagator
# )

# # Generate turbulent observation
# # add the atmosphere parameter
# speckle_cube = generate_multispectral_cube(
#     config,
#     pupil,
#     aperture,
#     focal,
#     wavelengths,
#     power_a,
#     power_b,
#     atmosphere=atmosphere,
#     propagator=propagator
# )

# print("Clean cube:", clean_cube.shape)
# print("Speckle cube:", speckle_cube.shape)


# # show the atmosphere
# phase = get_atmospheric_phase(
#     atmosphere,
#     config.reference_wavelength
# )

# # plt.imshow(
# #     phase.shaped,
# #     origin="lower",
# #     cmap="RdBu"
# # )

# # plt.title("Atmospheric Phase Screen at 553 nm")
# # plt.xlabel("Pupil x (pixels)")
# # plt.ylabel("Pupil y (pixels)")
# # plt.colorbar(label="Phase (rad)")
# # plt.show()

# # view the speckles
# fig, axes = plt.subplots(2, 8, figsize=(20, 6))

# half_fov = config.field_of_view_arcsec / 2

# extent = [
#     -half_fov, half_fov,
#     -half_fov, half_fov
# ]

# for i in range(len(wavelengths)):

#     vmax = max(
#         clean_cube[i].max(),
#         speckle_cube[i].max()
#     )

#     for row, cube in enumerate(
#         [clean_cube, speckle_cube]
#     ):

#         image = cube[i] / vmax

#         axes[row, i].imshow(
#             np.sqrt(image),
#             origin="lower",
#             cmap="inferno",
#             extent=extent,
#             vmin=0,
#             vmax=1
#         )

#         axes[row, i].set_xlim(-1, 1)
#         axes[row, i].set_ylim(-1, 1)

#         axes[row, i].set_xticks([])
#         axes[row, i].set_yticks([])

#     axes[0, i].set_title(
#         f"{BANDS[i]}: {wavelengths[i]*1e9:.0f} nm"
#     )

# axes[0, 0].set_ylabel("Diffraction limited")
# axes[1, 0].set_ylabel("Atmospheric turbulence")

# # plt.suptitle("Multispectral Speckle Imaging")
# # plt.tight_layout()
# # plt.show()

# # move my an interval
# evolve_atmosphere(atmosphere, 0.005)

# second_cube = generate_multispectral_cube(
#     config,
#     pupil,
#     aperture,
#     focal,
#     wavelengths,
#     power_a,
#     power_b,
#     atmosphere=atmosphere,
#     propagator=propagator
# )

# print(
#     "Identical frames:",
#     np.allclose(speckle_cube, second_cube)
# )

# # examine the v-band (our reference)
# band_index = 3

# fig, axes = plt.subplots(1, 3, figsize=(12, 4))

# vmax = max(
#     speckle_cube[band_index].max(),
#     second_cube[band_index].max()
# )

# for ax, image, title in zip(
#     axes[:2],
#     [
#         speckle_cube[band_index],
#         second_cube[band_index]
#     ],
#     ["t = 0 ms", "t = 5 ms"]
# ):
#     ax.imshow(
#         np.sqrt(image / vmax),
#         origin="lower",
#         cmap="inferno",
#         extent=extent,
#         vmin=0,
#         vmax=1
#     )

#     ax.set_title(title)

# difference = (
#     second_cube[band_index]
#     - speckle_cube[band_index]
# ) / vmax

# limit = np.abs(difference).max()

# axes[2].imshow(
#     difference,
#     origin="lower",
#     cmap="RdBu",
#     extent=extent,
#     vmin=-limit,
#     vmax=limit
# )

# axes[2].set_title("Frame difference")

# for ax in axes:
#     ax.set_xlim(-1, 1)
#     ax.set_ylim(-1, 1)
#     ax.set_xlabel("x (arcsec)")
#     ax.set_ylabel("y (arcsec)")

# # plt.tight_layout()
# # plt.show()


# """TEST DETECTOR MANUALLY"""
# from src.detector import (
#     detect,
#     get_total_detected_power
# )

# clean_detector = detect(clean_cube, focal)

# speckle_detector = detect(speckle_cube, focal)

# print("Detector shape:", speckle_detector.shape)

# print("Pixel area:", focal.weights)

# print("Raw peak intensity:", speckle_cube.max())

# print("Peak pixel power:", speckle_detector.max())

# clean_power = get_total_detected_power(clean_detector)

# speckle_power = get_total_detected_power(speckle_detector)

# expected_power = power_a + power_b

# print("\nBand | Expected | Clean | Turbulent")

# for i, band in enumerate(BANDS):
#     print(
#         f"{band:4s} | "
#         f"{expected_power[i]:8.4f} | "
#         f"{clean_power[i]:8.4f} | "
#         f"{speckle_power[i]:8.4f}"
#     )

# """
# TEST EXPORTING TO FITS
# """
# from src.export import save_fits

# test_data = np.stack([
#     detect(speckle_cube, focal),
#     detect(second_cube, focal)
# ])

# times = np.array([0.0, 0.005])

# filename = save_fits(
#     filename="output/test_speckle.fits",
#     data=test_data,
#     config=config,
#     wavelengths=wavelengths,
#     times=times,
#     power_a=power_a,
#     power_b=power_b,
#     overwrite=True
# )

# print("Saved:", filename)
# print("Dataset shape:", test_data.shape)


# """
# inspect fits file
# """
# import matplotlib.pyplot as plt
# from astropy.io import fits

# with fits.open("output/test_speckle.fits") as hdul:

#     image = hdul[0].data[0, 3]

#     wavelength = hdul["WAVELENGTHS"].data[
#         "WAVELENGTH"
#     ][3]

#     plt.imshow(
#         np.sqrt(image / image.max()),
#         origin="lower",
#         cmap="inferno"
#     )

#     plt.title(
#         f"Frame 0 — {wavelength:.0f} nm"
#     )

#     plt.colorbar(label="Display intensity")
#     plt.show()

import numpy as np
from astropy.io import fits

with fits.open(
    "output/multispectral_speckle.fits",
    checksum=True
) as hdul:

    hdul.verify("exception")

    data = hdul[0].data

    wavelengths = hdul["WAVELENGTHS"].data[
        "WAVELENGTH"
    ]

    times = hdul["TIMES"].data["TIME"]

    print("Shape:", data.shape)

    print("Wavelengths (nm):", wavelengths)

    print("Times (ms):", times * 1000)

    print("Finite:", np.all(np.isfinite(data)))

    print("Nonnegative:", np.all(data >= 0))

    print("Minimum:", data.min())

    print("Maximum:", data.max())

    print(
        "Temporal variation:",
        not np.allclose(
            data[0],
            data[-1],
            atol=0,
            rtol=1e-5
        )
    )

    print(
        "Mean detected power:",
        data.sum(
            axis=(-2, -1),
            dtype=np.float64
        ).mean(axis=0)
    )
