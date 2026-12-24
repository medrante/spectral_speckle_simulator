# Refactoring preview

- Five instantaneous multispectral frames instead of twenty; no active long-exposure generation.
- Consolidated sources and propagation into optics.py; cache stellar wavefronts and reuse optical resources across systems.
- Shared atmospheric phase per wavelength and frame; distinct system seeds.
- Fixed primary-V normalization, vectorized ground truth, detector power diagnostics.
- FITS cadence and time table, dataset manifest and shared optical signature validation.
- Original 50-star catalog and eight-band CSV transcribed from the refactoring branch.
- Reconstructed active modules in compact form; legacy modules and original tests not included. See README for verification limitations.
