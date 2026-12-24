"""Shared optical grids and incoherent stellar propagation."""
import numpy as np
import hcipy as hp
from src.atmosphere import get_atmospheric_phase

def create_pupil_grid(c): return hp.make_pupil_grid(c.pupil_pixels,diameter=c.telescope_diameter)
def create_aperture(c,pupil): return hp.make_circular_aperture(c.telescope_diameter)(pupil)
def create_focal_grid(c): return hp.make_uniform_grid([c.image_pixels]*2,[c.image_pixels*c.pixel_scale_rad]*2)
def build_optical_system(c):
    p=create_pupil_grid(c)
    return p,create_aperture(c,p),create_focal_grid(c)
def create_propagator(pupil,focal): return hp.FraunhoferPropagator(pupil,focal,focal_length=1.)
def optical_signature(c): return (c.telescope_diameter,c.pupil_pixels,c.image_pixels,c.pixel_scale_arcsec,c.reference_wavelength)
def initialize_optics(c):
    p,a,f=build_optical_system(c)
    return p,a,f,create_propagator(p,f),optical_signature(c)
def get_star_positions(c):
    t=np.deg2rad(c.position_angle_deg)
    return (0.,0.),(c.separation_rad*np.cos(t),c.separation_rad*np.sin(t)) if c.is_binary else None
def validate_source_powers(c,w,a,b):
    w,a,b=map(lambda x:np.asarray(x,dtype=float),(w,a,b))
    if w.ndim!=1 or not w.size or a.shape!=w.shape or b.shape!=w.shape or not all(np.isfinite(x).all() for x in (w,a,b)) or np.any(w<=0) or np.any(a<=0) or (np.any(b<=0) if c.is_binary else np.any(b!=0)): raise ValueError('Invalid spectral powers')
    return w,a,b
def create_stellar_wavefront(pupil,aperture,wavelength,power,position=(0.,0.)):
    # Angular offset is encoded as a pupil phase ramp.
    x,y=position
    phase=2*np.pi/wavelength*(pupil.x*x+pupil.y*y)
    wf=hp.Wavefront(hp.Field(aperture*np.exp(1j*phase),pupil),wavelength=wavelength)
    wf.total_power=power
    return wf
def create_system_wavefronts(c,pupil,aperture,wavelength,power_a,power_b=0.):
    a,b=get_star_positions(c)
    return create_stellar_wavefront(pupil,aperture,wavelength,power_a,a),None if b is None else create_stellar_wavefront(pupil,aperture,wavelength,power_b,b)
def prepare_wavefronts(c,pupil,aperture,w,a,b):
    w,a,b=validate_source_powers(c,w,a,b)
    return [create_system_wavefronts(c,pupil,aperture,l,pa,pb) for l,pa,pb in zip(w,a,b)]
def propagate_wavefront(wavefront,propagator): return propagator.forward(wavefront)
def form_system_image(a,b,propagator,atmosphere=None):
    # Copy cached fields before applying the shared atmospheric phase.
    phase=None if atmosphere is None else np.exp(1j*get_atmospheric_phase(atmosphere,a.wavelength))
    intensity=None
    for wf in (a,b):
        if wf is None: continue
        wf=wf.copy()
        if phase is not None: wf.electric_field *= phase
        image=np.asarray(propagator.forward(wf).intensity.shaped)
        # Independent stars add in intensity, not electric field.
        intensity=image if intensity is None else intensity+image
    return intensity
def generate_multispectral_cube(wavefronts,propagator,atmosphere=None):
    return np.stack([form_system_image(a,b,propagator,atmosphere) for a,b in wavefronts])
