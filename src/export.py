"""Self-describing FITS image products and scientific metadata."""
from pathlib import Path
import numpy as np
from astropy.io import fits
from src.config import ARCSEC_TO_RAD
from src.photometry import BANDS
from src.optics import get_star_positions,validate_source_powers
PRODUCT_TYPES=('ground_truth','diffraction_limited','speckle')
def create_header(c,product_type='speckle'):
    if product_type not in PRODUCT_TYPES: raise ValueError('Unknown product')
    h=fits.Header(); speckle=product_type=='speckle'; turb=speckle and c.enable_turbulence
    for k,v in dict(ORIGIN='Multispectral Speckle Simulator',SIMULATE=True,PRODTYPE=product_type,BUNIT='relative',FLUXNORM='reference_v',DIAMETER=c.telescope_diameter,PIXSCALE=c.pixel_scale_arcsec,FOV=c.field_of_view_arcsec,PUPILPIX=c.pupil_pixels,REFWAVE=c.reference_wavelength,DIFFLIM=c.diffraction_scale_arcsec,NSTARS=c.num_stars,LABEL=int(c.is_binary),STAR_A=c.star_a_id,STAR_B=c.star_b_id or 'NONE',TURB=turb,RANDSEED=c.random_seed,DATASEED=c.dataset_seed,SNAPSHOT=speckle).items(): h[k]=v
    if c.is_binary:
        h['SEP']=c.separation_arcsec; h['SEPLOD']=c.separation_lod; h['POSANGLE']=(c.position_angle_deg,'CCW from +x (deg)')
    if turb:
        h['ATMMODEL']='Frozen flow'; h['SEEING']=c.seeing_arcsec; h['R0']=c.fried_parameter; h['L0']=c.outer_scale; h['WINDSPD']=c.wind_speed
    # FITS axis order reverses NumPy axis order.
    for i in (1,2):
        h[f'CTYPE{i}']='LINEAR'; h[f'CUNIT{i}']='arcsec'; h[f'CDELT{i}']=c.pixel_scale_arcsec; h[f'CRPIX{i}']=(c.image_pixels+1)/2; h[f'CRVAL{i}']=0.
    h['CTYPE3']='BAND'; h['CRPIX3']=1.; h['CRVAL3']=1.; h['CDELT3']=1.
    if speckle:
        h['NSAMPLES']=c.num_frames; h['CADENCE']=c.frame_interval; h['CTYPE4']='TIME'; h['CUNIT4']='s'; h['CRPIX4']=1.; h['CRVAL4']=0.; h['CDELT4']=c.frame_interval
        h.add_history('Instantaneous snapshots, not integrated exposures.')
    h.add_history('Relative ECAS photometry; no absolute flux calibration.')
    h.add_history('Monochromatic effective wavelengths; see WAVELENGTHS.')
    h.add_history('Bilinear point sources.' if product_type=='ground_truth' else 'Ideal circular aperture and noiseless detector; no extinction.')
    return h
def _table(name,*cols): return fits.BinTableHDU.from_columns([fits.Column(**c) for c in cols],name=name)
def create_wavelength_hdu(w): return _table('WAVELENGTHS',dict(name='BAND',format='1A',array=BANDS),dict(name='WAVELENGTH',format='D',unit='nm',array=np.asarray(w)*1e9))
def create_time_hdu(t): return _table('TIMES',dict(name='FRAME',format='J',array=np.arange(len(t))),dict(name='TIME',format='D',unit='s',array=t))
def create_source_hdu(c):
    pos=np.asarray([p for p in get_star_positions(c) if p is not None])/ARCSEC_TO_RAD
    return _table('SOURCES',dict(name='STAR_ID',format='32A',array=[c.star_a_id]+([c.star_b_id] if c.is_binary else [])),dict(name='X',format='D',unit='arcsec',array=pos[:,0]),dict(name='Y',format='D',unit='arcsec',array=pos[:,1]))
def create_source_power_hdu(a,b): return _table('SOURCE_POWERS',dict(name='BAND',format='1A',array=BANDS),dict(name='POWER_A',format='D',array=a),dict(name='POWER_B',format='D',array=b))
def validate_export_data(data,config,wavelengths,times,power_a,power_b,product_type):
    w,a,b=validate_source_powers(config,wavelengths,power_a,power_b)
    if product_type not in PRODUCT_TYPES or w.shape!=(8,) or np.any(np.diff(w)<=0): raise ValueError('Invalid product or wavelengths')
    shape=(len(w),config.image_pixels,config.image_pixels)
    if product_type=='speckle':
        expected=np.arange(config.num_frames)*config.frame_interval
        if times is None or times.shape!=expected.shape or not np.allclose(times,expected,rtol=1e-9,atol=1e-12): raise ValueError('Invalid timestamps')
        shape=(config.num_frames,*shape)
    elif times is not None: raise ValueError('Static cube cannot have timestamps')
    if data.shape!=shape or not np.isfinite(data).all() or np.any(data<0): raise ValueError('Invalid image data')
def save_fits(filename,data,config,wavelengths,times=None,power_a=None,power_b=None,overwrite=False,product_type='speckle'):
    data=np.asarray(data,dtype=np.float32); w,a,b=map(lambda x:np.asarray(x,dtype=float),(wavelengths,power_a,power_b)); t=None if times is None else np.asarray(times,dtype=float)
    validate_export_data(data,config,w,t,a,b,product_type)
    hdus=[fits.PrimaryHDU(data,header=create_header(config,product_type)),create_wavelength_hdu(w),create_source_hdu(config),create_source_power_hdu(a,b)]
    if t is not None: hdus.append(create_time_hdu(t))
    path=Path(filename); path.parent.mkdir(parents=True,exist_ok=True)
    with fits.HDUList(hdus) as h: h.writeto(path,overwrite=overwrite,checksum=True)
    return path
