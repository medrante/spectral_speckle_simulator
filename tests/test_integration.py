import pytest
import numpy as np
pytest.importorskip('hcipy')
pytest.importorskip('astropy')
from astropy.io import fits
from src.config import SimulationConfig
from src.simulation import run_simulation
@pytest.mark.parametrize('secondary',[None,'SA94_07'])
def test_pipeline(tmp_path,secondary):
    c=SimulationConfig(star_b_id=secondary,enable_turbulence=False)
    r=run_simulation(c,tmp_path)
    assert r['products']['speckle'].shape==(5,8,128,128)
    with fits.open(r['paths']['speckle'],checksum=True) as h:
        assert np.allclose(h['TIMES'].data['TIME'],np.arange(5)*.05)
        assert np.array_equal(h[0].data,r['products']['speckle'])
def test_atmosphere_reproducible():
    c=SimulationConfig(num_frames=2)
    a=run_simulation(c,export_fits=False)['products']['speckle']
    b=run_simulation(c,export_fits=False)['products']['speckle']
    assert np.allclose(a,b,rtol=1e-6,atol=0)
    assert not np.array_equal(a[0],a[1])
