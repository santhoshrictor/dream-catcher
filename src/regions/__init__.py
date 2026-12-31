"""Region-wise (lobe-by-lobe) EEG feature extraction plugins."""

from src.regions.base import RegionOutput, RegionPlugin, match_10_20_channels, match_tabular_columns
from src.regions.central import CentralRegionPlugin
from src.regions.frontal import FrontalRegionPlugin
from src.regions.occipital import OccipitalRegionPlugin
from src.regions.parietal import ParietalRegionPlugin
from src.regions.temporal import TemporalRegionPlugin

REGION_REGISTRY: dict[str, type[RegionPlugin]] = {
    "frontal": FrontalRegionPlugin,
    "temporal": TemporalRegionPlugin,
    "parietal": ParietalRegionPlugin,
    "occipital": OccipitalRegionPlugin,
    "central": CentralRegionPlugin,
}


def get_region_plugin(name: str) -> RegionPlugin:
    """Instantiate a registered region plugin by name."""
    key = name.strip().lower()
    if key not in REGION_REGISTRY:
        raise ValueError(f"Unknown region {name!r}. Available: {sorted(REGION_REGISTRY.keys())}")
    return REGION_REGISTRY[key]()


__all__ = [
    "RegionOutput",
    "RegionPlugin",
    "FrontalRegionPlugin",
    "TemporalRegionPlugin",
    "ParietalRegionPlugin",
    "OccipitalRegionPlugin",
    "CentralRegionPlugin",
    "REGION_REGISTRY",
    "get_region_plugin",
    "match_10_20_channels",
    "match_tabular_columns",
]
