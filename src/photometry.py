"""Relative ECAS photometry; V is a proxy for ECAS v."""
from pathlib import Path
import numpy as np
import pandas as pd
DATA = Path(__file__).resolve().parents[1]/'data'
BANDS = list('subvwxpz')
def load_bands(path=DATA/'photometric_bands.csv'):
    return pd.read_csv(path).set_index('band').loc[BANDS,'lambda_eff_um'].to_numpy()*1e-6
def load_catalog(path=DATA/'stellar_catalog.csv'):
    c=pd.read_csv(path)
    cols=['V','s_v','u_v','b_v','v_w','v_x','v_p','v_z']
    c[cols]=c[cols].apply(pd.to_numeric,errors='raise')
    if c.star_id.isna().any() or c.star_id.duplicated().any() or not np.isfinite(c[cols]).all().all():
        raise ValueError('Invalid catalog')
    return c
def get_star(catalog,star_id):
    rows=catalog.loc[catalog.star_id==star_id]
    if len(rows)!=1: raise ValueError(f'Unknown star {star_id}')
    return rows.iloc[0]
def reconstruct_magnitudes(star):
    v=float(star.V)
    return v+np.array([star.s_v,star.u_v,star.b_v,0,-star.v_w,-star.v_x,-star.v_p,-star.v_z])
def magnitude_to_flux(magnitude):
    return 10.**(-.4*np.asarray(magnitude))
def relative_flux(a,b):
    return magnitude_to_flux(np.asarray(b)-a)
def get_source_powers(star_a,star_b=None):
    # Both stars share the primary V-band reference.
    a=magnitude_to_flux(reconstruct_magnitudes(star_a)-star_a.V)
    b=np.zeros_like(a) if star_b is None else magnitude_to_flux(reconstruct_magnitudes(star_b)-star_a.V)
    return a,b
