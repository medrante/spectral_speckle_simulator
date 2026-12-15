"""Shared instrument and observation configuration."""
from dataclasses import dataclass
ARCSEC_TO_RAD = 4.848136811e-6
@dataclass
class SimulationConfig:
    star_a_id: str = 'SA94_06'
    star_b_id: str | None = 'SA94_07'
    separation_arcsec: float = .10
    position_angle_deg: float = 0.

    # Fixed instrument properties
    telescope_diameter: float = 1.54
    pupil_pixels: int = 128
    image_pixels: int = 128
    pixel_scale_arcsec: float = .012
    reference_wavelength: float = 553e-9
    enable_turbulence: bool = True
    seeing_arcsec: float = 1.
    outer_scale: float = 25.
    wind_speed: float = 10.
    random_seed: int = 42

    # Instantaneous samples, not integrated exposures.
    num_frames: int = 5
    frame_interval: float = .05

    num_single_systems: int = 10
    num_binary_systems: int = 10
    
    min_separation_lod: float = .25
    max_separation_lod: float = 4.
    dataset_seed: int = 42

    # Imaging settings
    save_ground_truth: bool = True
    save_diffraction_limited: bool = True
    save_speckle: bool = True

    # Binary system settings
    separation_rad = property(lambda s:s.separation_arcsec*ARCSEC_TO_RAD)
    pixel_scale_rad = property(lambda s:s.pixel_scale_arcsec*ARCSEC_TO_RAD)
    field_of_view_arcsec = property(lambda s:s.image_pixels*s.pixel_scale_arcsec)
    fried_parameter = property(lambda s:.98*s.reference_wavelength/(s.seeing_arcsec*ARCSEC_TO_RAD))
    is_binary = property(lambda s:s.star_b_id is not None)
    num_stars = property(lambda s:2 if s.is_binary else 1)
    diffraction_scale_arcsec = property(lambda s:s.reference_wavelength/s.telescope_diameter/ARCSEC_TO_RAD)
    separation_lod = property(lambda s:s.separation_arcsec/s.diffraction_scale_arcsec)
    min_separation_arcsec = property(lambda s:s.min_separation_lod*s.diffraction_scale_arcsec)
    max_separation_arcsec = property(lambda s:s.max_separation_lod*s.diffraction_scale_arcsec)
