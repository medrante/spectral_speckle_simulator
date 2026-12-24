"""Orchestrate one system using reusable dataset-wide optics."""
from pathlib import Path
from time import perf_counter
import numpy as np
from src.photometry import load_catalog,load_bands,get_star,get_source_powers
from src.optics import initialize_optics,optical_signature,prepare_wavefronts,generate_multispectral_cube
from src.atmosphere import create_atmosphere,evolve_atmosphere
from src.detector import detect,summarize_captured_power,validate_captured_power
from src.ground_truth import generate_ground_truth_cube
from src.export import save_fits
def prepare_stellar_sources(config,catalog=None,wavelengths=None):
    catalog=load_catalog() if catalog is None else catalog
    wavelengths=load_bands() if wavelengths is None else wavelengths
    a,b=get_source_powers(get_star(catalog,config.star_a_id),get_star(catalog,config.star_b_id) if config.is_binary else None)
    return wavelengths,a,b
def generate_speckle_sequence(config,pupil,focal,propagator,wavefronts):
    if config.num_frames<1 or not np.isfinite(config.frame_interval) or config.frame_interval<=0: raise ValueError('Invalid temporal sampling')
    atmosphere=create_atmosphere(config,pupil)
    times=np.arange(config.num_frames)*config.frame_interval
    data=np.empty((len(times),len(wavefronts),config.image_pixels,config.image_pixels),dtype=np.float32)
    if atmosphere is None:
        data[:]=detect(generate_multispectral_cube(wavefronts,propagator),focal)
    else:
        # Evolve once per frame, not once per wavelength.
        for i,t in enumerate(times):
            evolve_atmosphere(atmosphere,t)
            data[i]=detect(generate_multispectral_cube(wavefronts,propagator,atmosphere),focal)
    return data,times
def run_simulation(config,output_dir='output',catalog=None,wavelengths=None,optics=None,*,export_fits=True,overwrite=False):
    start=perf_counter(); w,a,b=prepare_stellar_sources(config,catalog,wavelengths)
    p,ap,f,prop,sig=initialize_optics(config) if optics is None else optics
    if sig!=optical_signature(config): raise ValueError('Shared optical configuration mismatch')
    products={}; times=None
    if config.save_ground_truth: products['ground_truth']=generate_ground_truth_cube(config,f,w,a,b)
    if config.save_diffraction_limited or config.save_speckle:
        wavefronts=prepare_wavefronts(config,p,ap,w,a,b)
    if config.save_diffraction_limited: products['diffraction_limited']=detect(generate_multispectral_cube(wavefronts,prop),f)
    if config.save_speckle: products['speckle'],times=generate_speckle_sequence(config,p,f,prop,wavefronts)
    if not products: raise ValueError('No products selected')
    diagnostics={}; paths={}
    for name,cube in products.items():
        shape=(len(w),config.image_pixels,config.image_pixels)
        if name=='speckle': shape=(config.num_frames,*shape)
        if cube.shape!=shape or not np.isfinite(cube).all() or np.any(cube<0) or not np.any(cube): raise RuntimeError('Invalid cube')
        diagnostics[name]=summarize_captured_power(cube,a+b)
        validate_captured_power(diagnostics[name]['fraction'],name)
    if export_fits:
        paths={name:Path(output_dir)/f'{name}.fits' for name in products}
        if not overwrite and any(p.exists() for p in paths.values()): raise FileExistsError('Existing output')
        for name,cube in products.items(): save_fits(paths[name],cube,config,w,times=times if name=='speckle' else None,power_a=a,power_b=b,product_type=name,overwrite=overwrite)
    elapsed=perf_counter()-start
    print(f'{config.star_a_id} / {config.star_b_id or "Single"} | {elapsed:.2f} s')
    return dict(products=products,wavelengths=w,power_a=a,power_b=b,times=times,paths=paths,power_diagnostics=diagnostics,runtime_seconds=elapsed)
