from dataclasses import dataclass
import numpy as np

ARCSEC_TO_RAD = 4.848136811e-6


@dataclass
class SimulationConfig:

    # Stellar sources
    star_a_id: str = "SA94_06"
    star_b_id: str | None = "SA94_07"
    separation_arcsec: float = 0.10
    position_angle_deg: float = 0.0
    flux_normalization: str = "reference_v"

    # Telescope
    telescope_diameter: float = 1.54
    pupil_pixels: int = 128

    # Focal plane
    image_pixels: int = 128
    pixel_scale_arcsec: float = 0.012

    # Atmosphere
    enable_turbulence: bool = True
    enable_extinction: bool = False
    seeing_arcsec: float = 1.0
    reference_wavelength: float = 553e-9
    outer_scale: float = 25.0
    wind_speed: float = 10.0
    airmass: float = 1.0

    # Observation
    random_seed: int = 42

    # Short-exposure observations
    exposure_time: float = 0.005
    num_exposures: int = 20

    # Long-exposure observations
    long_exposure_time: float = 5.0
    long_exposure_time_step: float = 0.05

    # Detector
    enable_noise: bool = False

    # Dataset generation
    num_single_systems: int = 10
    num_binary_systems: int = 10

    # Binary separation in units of lambda / D
    min_separation_lod: float = 0.25
    max_separation_lod: float = 4.0

    dataset_seed: int = 42

    # Output selection - imaging products
    save_ground_truth: bool = True
    save_diffraction_limited: bool = True
    save_long_exposure: bool = True
    save_speckle: bool = False

    # Visualization
    save_figures: bool = False

    @property
    def separation_rad(self):
        return self.separation_arcsec * ARCSEC_TO_RAD

    @property
    def pixel_scale_rad(self):
        return self.pixel_scale_arcsec * ARCSEC_TO_RAD

    @property
    def field_of_view_arcsec(self):
        return self.image_pixels * self.pixel_scale_arcsec

    @property
    def fried_parameter(self):
        seeing_rad = self.seeing_arcsec * ARCSEC_TO_RAD

        return (
            0.98 * self.reference_wavelength
            / seeing_rad
        )

    @property
    def is_binary(self):
        return self.star_b_id is not None

    @property
    def num_stars(self):
        return 2 if self.is_binary else 1

    @property
    def separation_lod(self):
        return (
            self.separation_arcsec
            / self.diffraction_scale_arcsec
        )

    @property
    def diffraction_scale_arcsec(self):
        return (
            self.reference_wavelength
            / self.telescope_diameter
            / ARCSEC_TO_RAD
        )
    
    @property
    def min_separation_arcsec(self):
        return (
            self.min_separation_lod
            * self.diffraction_scale_arcsec
        )


    @property
    def max_separation_arcsec(self):
        return (
            self.max_separation_lod
            * self.diffraction_scale_arcsec
        )

    @property
    def num_long_exposure_samples(self):

        return int(
            np.ceil(
                self.long_exposure_time
                / self.long_exposure_time_step
            )
        )