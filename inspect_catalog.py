import matplotlib.pyplot as plt

from src.photometry import (
    load_catalog,
    load_bands,
    get_source_powers,
)


def main():

    catalog = load_catalog()
    wavelengths = load_bands() * 1e9

    print(f"Total stars: {len(catalog)}")

    fig, ax = plt.subplots(figsize=(12, 7))

    for _, star in catalog.iterrows():

        power_a, _ = get_source_powers(
            star_a=star,
            normalization="reference_v",
        )

        ax.plot(
            wavelengths,
            power_a,
            marker="o",
            alpha=0.6,
            label=star["star_id"],
        )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Relative photometric power")
    ax.set_title("ECAS Standard Stars")
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()