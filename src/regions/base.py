"""Base region plugin protocol/ABC and case-insensitive 10-20 channel matching."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.core.io_adapters import DataBundle


def normalize_channel_label(name: str) -> str:
    """Normalize a 10-20 channel label for case-insensitive matching.

    Strips common prefixes/suffixes (e.g., ``EEG ``, ``-REF``, ``-AVG``) and
    uppercases the label.
    """
    cleaned = name.strip().upper()
    cleaned = re.sub(r"^EEG[\s_\-]+", "", cleaned)
    cleaned = re.sub(r"[\s_\-]+(REF|AVG|LE|A1|A2|M1|M2)$", "", cleaned)
    cleaned = re.sub(r"[^A-Z0-9]", "", cleaned)
    return cleaned


def match_10_20_channels(
    ch_names: list[str],
    target_channels: tuple[str, ...] | list[str],
) -> dict[str, int]:
    """Match target canonical 10-20 channel labels to indices in ``ch_names``.

    Returns a dict mapping ``CANONICAL_NAME -> index`` for every target channel
    present in the montage (case-insensitive).
    """
    target_set = {normalize_channel_label(t): t.upper() for t in target_channels}
    matched: dict[str, int] = {}
    for idx, ch in enumerate(ch_names):
        norm = normalize_channel_label(ch)
        if norm in target_set:
            canonical = target_set[norm]
            if canonical not in matched:
                matched[canonical] = idx
    return matched


def match_tabular_columns(
    columns: list[str],
    target_channels: tuple[str, ...] | list[str],
) -> list[str]:
    """Match tabular bandpower feature columns belonging to target 10-20 channels.

    Matches channel tokens at word/delimiter boundaries (e.g., ``Fp1_alpha_power``,
    ``alpha_AF7``, ``f3-beta``) to avoid false hits such as ``F3`` matching ``F30``.
    """
    targets = [t.upper() for t in target_channels]
    patterns = [
        re.compile(rf"(?:^|[_\-\s\.]){re.escape(t)}(?:$|[_\-\s\.])", re.IGNORECASE)
        for t in targets
    ]
    matched_cols: list[str] = []
    for col in columns:
        if any(pat.search(col) for pat in patterns):
            matched_cols.append(col)
    return matched_cols


@dataclass
class RegionOutput:
    """Output returned by every ``RegionPlugin.extract(bundle)`` call."""

    region: str
    features: pd.DataFrame
    skipped: bool = False
    reason: str | None = None
    info: dict[str, Any] = field(default_factory=dict)


class RegionPlugin(ABC):
    """Abstract base class for cortical lobe feature extraction plugins."""

    name: str = "base"
    stage: int = 0
    implemented: bool = False
    target_channels: tuple[str, ...] = ()
    asymmetry_pairs: tuple[tuple[str, str], ...] = ()  # (right, left)

    @abstractmethod
    def extract(self, bundle: DataBundle) -> RegionOutput:
        """Extract region features or safely return a skipped ``RegionOutput``."""
        raise NotImplementedError
