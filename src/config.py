from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    star_a: str = 'SA94_06'
    star_b: str = 'SA94_07'
    diameter_m: float = 1.0
    separation_arcsec: float = 0.12
    pupil_pixels: int = 128
    image_pixels: int = 128
    pixel_scale_arcsec: float = 0.012
