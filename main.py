from src.config import SimulationConfig
from src.simulation import run_simulation


def main():

    # Configure stellar system

    config = SimulationConfig(

        star_a_id="SA94_06",
        star_b_id="SA94_07",

        separation_arcsec=0.10,
        position_angle_deg=45.0,

        flux_normalization="reference_v",

        # Atmospheric configuration
        enable_turbulence=True,

        seeing_arcsec=1.0,

        # Temporal configuration
        long_exposure_time=5.0,
        long_exposure_time_step=0.05,

        num_exposures=20,
        exposure_time=0.005,

        # Imaging products
        save_ground_truth=True,
        save_diffraction_limited=True,
        save_long_exposure=True,
        save_speckle=False,

        # 5. Visualization
        save_figures=True
    )

    # Run simulation
    result = run_simulation(
        config,
        output_dir="output/example_system",
        export_fits=True,
        overwrite=True
    )

    # Display saved output paths
    print("\nGENERATED FITS FILES")

    for name, path in result["paths"].items():

        print(f"{name}: {path}")

    print("\nGENERATED FIGURES")

    for name, path in result["figure_paths"].items():

        print(f"{name}: {path}")


if __name__ == "__main__":

    main()
