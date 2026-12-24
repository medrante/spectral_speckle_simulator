from dataclasses import replace
import numpy as np

from src.config import SimulationConfig
from src.simulation import run_simulation

config = SimulationConfig(
    star_a_id="SA94_06",
    star_b_id="SA94_07",
    separation_arcsec=0.10,
    position_angle_deg=45.0,
    enable_turbulence=True,
    random_seed=42,
    num_frames=5,
    frame_interval=0.05,
    save_ground_truth=True,
    save_diffraction_limited=True,
    save_speckle=True
)

# Repeat the same observation with the same seed.
a = run_simulation(config, export_fits=False)
b = run_simulation(config, export_fits=False)

# Change only the atmospheric seed.
c = run_simulation(
    replace(config, random_seed=43),
    export_fits=False
)

pa = a["products"]
pb = b["products"]
pc = c["products"]

print("\nReproducibility results:")

print("Same seed, identical speckle:",
      np.array_equal(pa["speckle"], pb["speckle"]))

print("Same seed, equivalent speckle:",
      np.allclose(pa["speckle"], pb["speckle"],
                  rtol=1e-6, atol=1e-10))

print("Different seed, different speckle:",
      not np.allclose(pa["speckle"], pc["speckle"],
                      rtol=1e-6, atol=1e-10))

print("Ground truth unchanged:",
      np.array_equal(pa["ground_truth"],
                     pc["ground_truth"]))

print("Diffraction limited unchanged:",
      np.array_equal(pa["diffraction_limited"],
                     pc["diffraction_limited"]))