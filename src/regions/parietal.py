"""Stage 3 (FULL IMPLEMENTATION): Parietal lobe EEG feature extractor.

Target 10-20 / 10-10 parietal & centro-parietal channels:
    P3, P4, PZ, P1, P2, P7, P8, CP3, CP4, CPZ

Note on modern 10-10 aliases:
    - P7 <-> T5 (legacy posterior temporal) and P8 <-> T6.
    - P7/P8 are matched directly here without overlapping with
      ``TemporalRegionPlugin`` (which excludes P7/P8).

Homologous asymmetry pairs (right - left):
    (P4, P3), (P2, P1), (P8, P7), (CP4, CP3)

Supports both 3D epoch bundles (``mode='epochs'``) and tabular bandpower
DataFrames (``mode='tabular'``), with safe degradation when parietal channels
are missing or only partially present.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.dsp import DEFAULT_BANDS, bandpower_and_de
from src.core.io_adapters import DataBundle
from src.regions.base import (
    RegionOutput,
    RegionPlugin,
    match_10_20_channels,
    match_tabular_columns,
)


class ParietalRegionPlugin(RegionPlugin):
    """Full Stage 3 plugin for parietal and centro-parietal features."""

    name = "parietal"
    stage = 3
    implemented = True
    target_channels = ("P3", "P4", "PZ", "P1", "P2", "P7", "P8", "CP3", "CP4", "CPZ")
    asymmetry_pairs = (
        ("P4", "P3"),
        ("P2", "P1"),
        ("P8", "P7"),
        ("CP4", "CP3"),
    )

    def extract(self, bundle: DataBundle) -> RegionOutput:
        if bundle.mode == "epochs":
            return self._extract_from_epochs(bundle)
        if bundle.mode == "tabular":
            return self._extract_from_tabular(bundle)
        return RegionOutput(
            region=self.name,
            features=pd.DataFrame(),
            skipped=True,
            reason=f"Unsupported bundle mode: {bundle.mode!r}",
            info={"skipped": True, "matched_channels": [], "asymmetry_pairs": []},
        )

    def _extract_from_epochs(self, bundle: DataBundle) -> RegionOutput:
        assert bundle.X_epochs is not None
        if bundle.sfreq is None:
            raise ValueError("DataBundle.sfreq is required for epochs mode.")

        matched = match_10_20_channels(bundle.ch_names, self.target_channels)
        if not matched:
            return RegionOutput(
                region=self.name,
                features=pd.DataFrame(index=range(bundle.X_epochs.shape[0])),
                skipped=True,
                reason="No parietal 10-20 channels found in montage.",
                info={"skipped": True, "matched_channels": [], "asymmetry_pairs": []},
            )

        active_pairs = [
            (right, left)
            for right, left in self.asymmetry_pairs
            if right in matched and left in matched
        ]

        rows: list[dict[str, float]] = []
        n_epochs = bundle.X_epochs.shape[0]
        for ep_idx in range(n_epochs):
            row: dict[str, float] = {}
            per_ch_bp: dict[str, dict[str, float]] = {}
            per_ch_de: dict[str, dict[str, float]] = {}

            for ch_label, ch_idx in matched.items():
                feats = bandpower_and_de(bundle.X_epochs[ep_idx, ch_idx, :], fs=bundle.sfreq)
                per_ch_bp[ch_label] = feats["bandpower"]
                per_ch_de[ch_label] = feats["de"]

                for band_name in DEFAULT_BANDS:
                    row[f"{ch_label}_{band_name}_bp"] = feats["bandpower"][band_name]
                    row[f"{ch_label}_{band_name}_de"] = feats["de"][band_name]
                row[f"{ch_label}_broadband_de"] = feats["signal_de"]["broadband"]

            for right, left in active_pairs:
                for band_name in DEFAULT_BANDS:
                    row[f"ASYM_{right}_minus_{left}_{band_name}_bp"] = (
                        per_ch_bp[right][band_name] - per_ch_bp[left][band_name]
                    )
                    row[f"ASYM_{right}_minus_{left}_{band_name}_de"] = (
                        per_ch_de[right][band_name] - per_ch_de[left][band_name]
                    )

            rows.append(row)

        feat_df = pd.DataFrame(rows)
        return RegionOutput(
            region=self.name,
            features=feat_df,
            skipped=False,
            reason=None,
            info={
                "skipped": False,
                "mode": "epochs",
                "matched_channels": sorted(matched.keys()),
                "asymmetry_pairs": [f"{r}-{l}" for r, l in active_pairs],
                "n_features": int(feat_df.shape[1]),
            },
        )

    def _extract_from_tabular(self, bundle: DataBundle) -> RegionOutput:
        assert bundle.X_table is not None
        df = bundle.X_table
        matched_cols = match_tabular_columns(list(df.columns), self.target_channels)

        if not matched_cols:
            return RegionOutput(
                region=self.name,
                features=pd.DataFrame(index=df.index),
                skipped=True,
                reason="No parietal channel columns found in tabular input.",
                info={"skipped": True, "matched_channels": [], "asymmetry_pairs": []},
            )

        out = df[matched_cols].copy()
        numeric_cols = out.select_dtypes(include=[np.number]).columns.tolist()
        out = out[numeric_cols]

        active_pairs: list[str] = []
        col_lookup = {c.upper(): c for c in numeric_cols}
        for right, left in self.asymmetry_pairs:
            pair_added = False
            for col_up, col_orig in list(col_lookup.items()):
                if col_up.startswith(f"{right}_") or col_up.startswith(f"{right}-"):
                    sep = col_up[len(right)]
                    left_up = f"{left}{sep}{col_up[len(right) + 1 :]}"
                    if left_up in col_lookup:
                        suffix = col_orig[len(right) + 1 :]
                        asym_col = f"ASYM_{right}_minus_{left}_{suffix}"
                        out[asym_col] = df[col_orig] - df[col_lookup[left_up]]
                        pair_added = True
            if pair_added:
                active_pairs.append(f"{right}-{left}")

        matched_ch_labels = sorted(
            {
                ch
                for ch in self.target_channels
                if match_tabular_columns(numeric_cols, [ch])
            }
        )
        return RegionOutput(
            region=self.name,
            features=out,
            skipped=False,
            reason=None,
            info={
                "skipped": False,
                "mode": "tabular",
                "matched_channels": matched_ch_labels,
                "matched_columns": numeric_cols,
                "asymmetry_pairs": active_pairs,
                "n_features": int(out.shape[1]),
            },
        )
