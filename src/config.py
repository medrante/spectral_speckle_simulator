from dataclasses import dataclass


ARCSEC_TO_RAD = 4.848136811e-6


@dataclass
class SimulationConfig:

    # Stellar sources
    star_a_id: str = "SA94_06"
    star_b_id: str = "SA94_07"
    separation_arcsec: float = 0.10
    position_angle_deg: float = 0.0

    # Telescope
    telescope_diameter: float = 1.54
    pupil_pixels: int = 256

    # Focal plane
    image_pixels: int = 256
    pixel_scale_arcsec: float = 0.02

    # Atmosphere
    enable_turbulence: bool = True
    enable_extinction: bool = False
    seeing_arcsec: float = 1.0
    reference_wavelength: float = 553e-9
    outer_scale: float = 25.0
    wind_speed: float = 10.0
    airmass: float = 1.0

    # Observation
    exposure_time: float = 0.005
    num_exposures: int = 20
    random_seed: int = 42

    # Detector
    enable_noise: bool = False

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
