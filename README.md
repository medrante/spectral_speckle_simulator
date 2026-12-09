# ECAS multispectral speckle simulator — Day 1

Python 3.10+ recommended. From the project root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
python main.py
```

On Windows activate with `.venv\Scripts\activate` instead.

Input CSVs are transcribed from Tables I and V of Tedesco, Tholen and Zellner's asteroid survey (first five SA 94 stars). The original uncertainties and observational metadata are omitted. The uppercase V magnitude is assumed to approximate ECAS v; verify against the paper for calibrated work. Each filter is represented by its peak wavelength; bandwidth and transmission are retained but not applied. Relative flux is normalized separately per band, so cross-band absolute flux and photon counts are not modeled. The two stars are an artificial pair, not a claimed binary. Default 1 m aperture, 0.12 arcsec separation, and 0.012 arcsec pixel scale are illustrative and editable in src/config.py. No atmosphere, noise, or detector response yet. Images share an angular grid; independent source intensities are added. The FITS primary array is (band,y,x), with exact wavelengths in the BANDS extension rather than a falsely linear wavelength axis. PNG panels are independently display-scaled.

Outputs: derived magnitudes, relative flux CSV, FITS cube and PNG preview. `src/atmosphere.py` is a future extension point, not a turbulence implementation.
