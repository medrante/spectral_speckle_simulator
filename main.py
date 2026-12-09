from pathlib import Path
import pandas as pd
from src.config import Config
from src.photometry import BANDS, reconstruct_magnitudes, relative_flux

ROOT = Path(__file__).resolve().parent

def main():
    # import other functions
    from src.propagation import simulate_cube
    from src.export import save_fits
    from src.visualization import plot_cube

    config = Config()
    out = ROOT / 'outputs'
    out.mkdir(exist_ok=True)

    # retrieve the first five stars and the filters used in the experiment
    # from this paper: https://ui.adsabs.harvard.edu/abs/1982AJ.....87.1585T/abstract

    stars = pd.read_csv(ROOT / 'data/stellar_catalog.csv')
    filters = pd.read_csv(ROOT / 'data/photometric_bands.csv').set_index('band').loc[BANDS].reset_index()
    
    mags = reconstruct_magnitudes(stars)
    mags.to_csv(out / 'stellar_magnitudes.csv', index=False)
    a, b = relative_flux(mags, config.star_a, config.star_b)
    wavelengths = filters['wavelength_um'].to_numpy() * 1e-6
    pd.DataFrame({'band': BANDS, 'wavelength_m': wavelengths, 'flux_a': a, 'flux_b': b}).to_csv(out / 'relative_fluxes.csv', index=False)
    cube = simulate_cube(config, wavelengths, a, b)
    save_fits(out / 'multispectral_cube.fits', cube, filters, a, b, config)
    plot_cube(cube, filters, out / 'multispectral_cube.png')
    print('Cube shape:', cube.shape, '\nOutputs:', out)

if __name__ == '__main__':
    main()
