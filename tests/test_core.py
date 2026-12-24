import numpy as np
from src.config import SimulationConfig
from src.photometry import load_catalog,load_bands,get_source_powers
from src.dataset import generate_dataset
from src.detector import summarize_captured_power

def test_catalog():
    c=load_catalog(); assert len(c)==50; assert len(load_bands())==8
    a,b=get_source_powers(c.iloc[0],c.iloc[1]); assert a[3]==1; assert np.all(b>0)
def test_config():
    c=SimulationConfig(); assert c.num_frames==5; assert np.isclose(c.field_of_view_arcsec,1.536)
def test_dataset():
    c=SimulationConfig(); catalog=load_catalog(); a=generate_dataset(catalog,c); b=generate_dataset(catalog,c)
    assert a==b and len(a)==20 and len({s.config.random_seed for s in a})==20
    assert all(s.config.telescope_diameter==c.telescope_diameter for s in a)
def test_detector():
    d=np.ones((5,8,2,2),dtype=np.float32); s=summarize_captured_power(d,np.full(8,4)); assert np.all(s['fraction']==1)
