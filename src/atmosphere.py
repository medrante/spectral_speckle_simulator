"""Frozen-flow atmospheric snapshots."""
import inspect
import numpy as np
import hcipy as hp
def create_atmosphere(config,pupil_grid):
    if not config.enable_turbulence: return None
    if config.seeing_arcsec<=0: raise ValueError('Seeing must be positive')
    cn=hp.Cn_squared_from_fried_parameter(config.fried_parameter,config.reference_wavelength)
    kwargs=dict(velocity=[config.wind_speed,0])
    # Require an explicit RNG-capable HCIPy API rather than silently ignoring seeds.
    params=inspect.signature(hp.InfiniteAtmosphericLayer).parameters
    if 'rng' in params: kwargs['rng']=np.random.default_rng(config.random_seed)
    elif 'seed' in params: kwargs['seed']=config.random_seed
    else: raise RuntimeError('HCIPy atmospheric layer does not expose rng or seed; verify compatible version.')
    return hp.InfiniteAtmosphericLayer(pupil_grid,cn,config.outer_scale,**kwargs)
def evolve_atmosphere(atmosphere,time):
    if atmosphere is not None: atmosphere.evolve_until(float(time))
def get_atmospheric_phase(atmosphere,wavelength):
    return atmosphere.phase_for(wavelength)
def apply_turbulence(wavefront,atmosphere):
    return wavefront.copy() if atmosphere is None else atmosphere.forward(wavefront)
