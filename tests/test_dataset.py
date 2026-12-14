import numpy as np
import pytest
import pandas as pd

from src.config import SimulationConfig
from src.photometry import load_catalog

from src.dataset import (
    generate_dataset,
    generate_metadata
)


@pytest.fixture
def catalog():
    return load_catalog()


@pytest.fixture
def config():
    return SimulationConfig(
        num_single_systems=10,
        num_binary_systems=10,
        dataset_seed=42
    )


@pytest.fixture
def systems(catalog, config):
    return generate_dataset(catalog, config)

def test_dataset_size(systems):
    assert len(systems) == 20


def test_class_balance(systems):

    singles = [
        s for s in systems if s.label == 0
    ]

    binaries = [
        s for s in systems if s.label == 1
    ]

    assert len(singles) == 10
    assert len(binaries) == 10
    
def test_single_systems(systems):

    for system in systems:

        if system.label == 0:

            assert system.config.star_b_id is None

            assert system.config.separation_arcsec == 0

def test_binary_systems(systems, config):

    for system in systems:

        if system.label == 1:

            cfg = system.config

            assert cfg.star_b_id is not None

            assert cfg.star_a_id != cfg.star_b_id

            assert (
                config.min_separation_arcsec
                <= cfg.separation_arcsec
                <= config.max_separation_arcsec
            )

            assert 0 <= cfg.position_angle_deg < 360

def test_unique_binary_pairs(systems):

    pairs = [
        frozenset([
            s.config.star_a_id,
            s.config.star_b_id
        ])
        for s in systems
        if s.label == 1
    ]

    assert len(pairs) == len(set(pairs))

def test_unique_system_ids(systems):

    ids = [
        s.system_id for s in systems
    ]

    assert len(ids) == len(set(ids))

def test_reproducibility(catalog, config):

    dataset_a = generate_dataset(
        catalog, config
    )

    dataset_b = generate_dataset(
        catalog, config
    )

    metadata_a = generate_metadata(
        dataset_a, catalog
    )

    metadata_b = generate_metadata(
        dataset_b, catalog
    )

    pd.testing.assert_frame_equal(
        metadata_a,
        metadata_b
    )


def test_instrument_parameters(systems, config):

    for system in systems:

        cfg = system.config

        assert (
            cfg.telescope_diameter
            == config.telescope_diameter
        )

        assert (
            cfg.pixel_scale_arcsec
            == config.pixel_scale_arcsec
        )

        assert (
            cfg.image_pixels
            == config.image_pixels
        )

        assert (
            cfg.seeing_arcsec
            == config.seeing_arcsec
        )

def test_metadata(systems, catalog):

    metadata = generate_metadata(
        systems,
        catalog
    )

    assert len(metadata) == len(systems)

    assert metadata["system_id"].is_unique

    singles = metadata[
        metadata["label"] == 0
    ]

    binaries = metadata[
        metadata["label"] == 1
    ]

    assert singles["star_b_id"].isna().all()

    assert singles["separation_arcsec"].isna().all()

    assert np.all(
        singles["flux_ratio_v"] == 0
    )

    assert np.all(
        binaries["flux_ratio_v"] > 0
    )

    assert np.all(
        binaries["flux_ratio_v"] <= 1
    )