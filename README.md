# Multispectral speckle simulator — refactoring preview

Python 3.10+ recommended. Install `python -m pip install -r requirements.txt`, then run `python -m pytest -q`, `python main.py` or `python generate_dataset.py` from this directory.

The default dataset has ten single and ten binary systems. Each has eight monochromatic bands, five instantaneous atmospheric snapshots at 50 ms cadence, a ground-truth cube and a diffraction-limited cube. Speckle arrays are (time, band, y, x). Optical grids and propagator are shared across systems. The photometric normalization is relative to the primary V magnitude; these are not calibrated photon counts.

## Verification status
Four dependency-independent tests passed and one integration test module was skipped because HCIPy is unavailable. Syntax compilation passed. HCIPy atmospheric RNG compatibility, actual propagation, spatial FITS coordinates, FITS round trips and performance remain unverified. The atmosphere constructor deliberately fails if the installed HCIPy version does not expose a supported RNG or seed argument. No runtime benchmark is claimed.

This preview reconstructs the active pipeline from the chat drafts. It does not contain the original legacy long-exposure implementation, visualization module, inspection scripts or full original regression suite; those remain in the original repository. Do not replace the original repository wholesale. The included tests are a smaller new smoke-test suite. No GitHub changes were made while assembling this archive.

Dataset output refuses nonempty directories. An interrupted run may leave incomplete products alongside the planned metadata manifest. Repeated stellar identities are permitted when sampling beyond the catalog capacity; group related observations appropriately when splitting data for ML.
