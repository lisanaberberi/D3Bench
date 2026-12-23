"""
This module contains the configuration of the datasets and tools used in the
benchmarking process.
"""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Type

from dxbench import datasets, tools
from dxbench.config import Criteria, Datafile, Framework, scenarios_path
from dxbench.datasets import Dataset
from dxbench.results import Results
from dxbench.tools import Tool

# pylint: disable=too-few-public-methods


# Dataset classes keyed by datafile name. Scenarios (see dxbench.scenario)
# instantiate these directly with per-scenario boundary/building_id/path;
# DATASETS below covers the plain-CLI path with fixed defaults.
DATASET_CLASSES: dict[Datafile, Type[Dataset]] = {
    "energy": datasets.DataEnergy,
    "occupancy": datasets.DataOccupancy,
    "motor": datasets.DataMotor,
    "motor_prior": datasets.DataMotorPrior,
    "elec2": datasets.DataElec2,
    "elec2_injected": datasets.DataElec2Injected,
}

# Initialize the tools constant
TOOLS: dict[Framework, Type[Tool]] = {
    "Frouros": tools.Frouros,
    "Evidently": tools.Evidently,
    "NannyML": tools.NannyML,
    "Alibi-Detect": tools.AlibiDetect,
    "River": tools.River,
    "Menelaus": tools.Menelaus,
}

# Canonical scenario TOML per datafile -- the single source of truth for each
# dataset's split boundary/current_regions/building_id (see scenarios/*.toml).
# The plain `--datafile` CLI path (no --scenario) below builds DATASETS from
# these instead of duplicating the same split values as Python literals,
# which had drifted out of sync with the scenario files (e.g. "energy" here
# used to default to Options' boundary (2022-01-01) while
# scenarios/energy_covariate.toml has always split on 2020-04-01).
# Anchored to config.scenarios_path (project-root-relative, not cwd-relative)
# so that importing dxbench works from any working directory.
_CANONICAL_SCENARIOS: dict[Datafile, Path] = {
    "energy": scenarios_path / "energy_covariate.toml",
    "occupancy": scenarios_path / "occupancy_covariate.toml",
    "motor": scenarios_path / "french_motor_covariate.toml",
    "motor_prior": scenarios_path / "french_motor_prior.toml",
    "elec2": scenarios_path / "elec2_concept.toml",
    "elec2_injected": scenarios_path / "elec2_injected_concept.toml",
}


class _LazyDatasets(Mapping):
    """Datasets keyed by datafile name, each read from disk on first access.

    Reading them all at import time needed every scenario TOML and datafile to
    be present, so `import dxbench` failed outside a full checkout.
    """

    def __init__(self) -> None:
        self._loaded: dict[Datafile, Dataset] = {}

    def __getitem__(self, name: Datafile) -> Dataset:
        # Local import: dxbench.scenario itself imports DATASET_CLASSES and
        # TOOLS from this module.
        from dxbench.scenario import Scenario  # pylint: disable=import-outside-toplevel

        if name not in self._loaded:
            self._loaded[name] = Scenario.from_toml(_CANONICAL_SCENARIOS[name]).load_dataset()
        return self._loaded[name]

    def __iter__(self) -> Iterator[Datafile]:
        return iter(_CANONICAL_SCENARIOS)

    def __len__(self) -> int:
        return len(_CANONICAL_SCENARIOS)


# Initialize the datasets constant (plain-CLI path with fixed defaults).
DATASETS: Mapping[Datafile, Dataset] = _LazyDatasets()
