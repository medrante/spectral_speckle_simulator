from src.config import SimulationConfig
from src.simulation import run_simulation
if __name__=='__main__':
    # Change the configs in the following lines
    config=SimulationConfig(
        position_angle_deg=45.,

        enable_turbulence=True,
        seeing_arcsec=1.0,
        random_seed=42,

        # Temporal Sampling
        num_frames=5,
        frame_interval=0.05,

        # Imaging Products
        save_ground_truth=True,
        save_diffraction_limited=True,
        save_speckle=True
    )
    run_simulation(config,output_dir='output/example_system',overwrite=True)
