"""Reproducible stellar configurations sharing one instrument."""
from dataclasses import dataclass,replace
from itertools import combinations
import numpy as np
import pandas as pd
from src.config import SimulationConfig
@dataclass
class StellarSystem:
    system_id: str
    config: SimulationConfig
    label=property(lambda s:int(s.config.is_binary))
    system_type=property(lambda s:'binary' if s.label else 'single')
def generate_single_systems(catalog,base_config,rng):
    n=base_config.num_single_systems
    ids=catalog.star_id.to_numpy()
    return [StellarSystem(f'single_{i+1:03d}',replace(base_config,star_a_id=str(a),star_b_id=None,separation_arcsec=0.,position_angle_deg=0.)) for i,a in enumerate(rng.choice(ids,n,replace=n>len(ids)))]
def generate_binary_systems(catalog,base_config,rng):
    c=base_config; n=c.num_binary_systems
    if n==0: return []
    stars=catalog.set_index('star_id'); pairs=list(combinations(stars.index,2))
    if not 0<c.min_separation_arcsec<=c.max_separation_arcsec: raise ValueError('Invalid separation range')
    systems=[]
    for i,k in enumerate(rng.choice(len(pairs),n,replace=n>len(pairs))):
        a,b=pairs[k]
        if stars.loc[a,'V']>stars.loc[b,'V']: a,b=b,a
        systems.append(StellarSystem(f'binary_{i+1:03d}',replace(c,star_a_id=a,star_b_id=b,separation_arcsec=rng.uniform(c.min_separation_arcsec,c.max_separation_arcsec),position_angle_deg=rng.uniform(0,360))))
    return systems
def generate_dataset(catalog,base_config):
    rng=np.random.default_rng(base_config.dataset_seed)
    systems=generate_single_systems(catalog,base_config,rng)+generate_binary_systems(catalog,base_config,rng)
    # Unique atmospheric seeds across the dataset.
    for s,seed in zip(systems,rng.choice(2**32,len(systems),replace=False)):
        s.config=replace(s.config,random_seed=int(seed))
    rng.shuffle(systems)
    return systems
def generate_metadata(systems,catalog):
    stars=catalog.set_index('star_id'); rows=[]
    for s in systems:
        c=s.config; a,b=c.star_a_id,c.star_b_id
        delta=float(stars.loc[b,'V']-stars.loc[a,'V']) if b else None
        rows.append(dict(system_id=s.system_id,system_type=s.system_type,label=s.label,star_a_id=a,star_b_id=b,spectral_type_a=stars.loc[a,'spectral_type'],spectral_type_b=stars.loc[b,'spectral_type'] if b else None,separation_arcsec=c.separation_arcsec if b else None,separation_lod=c.separation_lod if b else None,position_angle_deg=c.position_angle_deg if b else None,delta_v=delta,flux_ratio_v=10**(-.4*delta) if b else 0.,flux_normalization='reference_v',turbulence_enabled=c.enable_turbulence,seeing_arcsec=c.seeing_arcsec,num_frames=c.num_frames if c.save_speckle else 0,frame_interval=c.frame_interval if c.save_speckle else None,random_seed=c.random_seed,dataset_seed=c.dataset_seed))
    return pd.DataFrame(rows)
