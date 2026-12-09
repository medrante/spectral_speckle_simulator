from pathlib import Path
import numpy as np
import pandas as pd
from src.photometry import reconstruct_magnitudes, relative_flux, BANDS

def test_catalog():
    catalog = pd.read_csv(Path(__file__).resolve().parents[1] / 'data/stellar_catalog.csv')
    mags = reconstruct_magnitudes(catalog)
    assert mags.shape == (5, 10)
    np.testing.assert_allclose(mags.iloc[1][BANDS].to_numpy(dtype=float), [11.321,10.983,9.656,8.855,8.364,8.024,7.910,7.814])
    a,b = relative_flux(mags,'SA94_06','SA94_07')
    np.testing.assert_allclose(a,1)
    assert b[0] < 0.1 and b[-1] > 2
