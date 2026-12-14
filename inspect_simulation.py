from src.config import SimulationConfig
from src.simulation import run_simulation


def main():

    config = SimulationConfig(
        star_a_id="SA94_06",
        star_b_id="SA94_07",

        separation_arcsec=0.10,
        position_angle_deg=45.0,

        enable_turbulence=True,

        save_ground_truth=True,
        save_diffraction_limited=True,
        save_long_exposure=True,
        save_speckle=True,

        save_figures=False,

        long_exposure_time=0.1,
        long_exposure_time_step=0.005,

        num_exposures=5,
        exposure_time=0.005
    )

    result = run_simulation(
        config,
        output_dir="output/simulation_check",
        export_fits=True,
        overwrite=True
    )

    print("\nGenerated products:")

    for name, path in result["paths"].items():

        print(
            f"{name}: "
            f"{result['products'][name].shape}"
        )

        print(f"  Saved to: {path}")


if __name__ == "__main__":
    main()