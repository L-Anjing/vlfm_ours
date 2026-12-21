"""Process-local configuration for V1.4/V1.5 search and minimal V2 multi-instance."""
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SearchV2Config:
    mode: str = "active"  # active, shadow
    cycle_fix: bool = True
    selection: str = "evidence"  # original, evidence
    persistence: str = "progress"  # original, progress
    evidence: str = "accumulated"  # off, binary, maximum, accumulated
    semantic_ranking: bool = True
    multi_instance: bool = False

    # Surface-aware evidence: 2.5D height-banded sparse surface voxels.
    n_bands: int = 8
    band_height: float = 0.25
    pixel_stride: int = 3
    far_fraction: float = 0.95
    view_translation: float = 0.25
    view_rotation_deg: float = 15.0

    # Evidence-aware frontier selection.
    min_known_support: float = 0.25  # m^2-equivalent surface support
    tau_repeat: float = 0.80
    min_open_unknown: float = 0.50  # m of reachable unknown boundary preserved
    virtual_far_fraction: float = 0.95
    virtual_pixel_bin: int = 4
    virtual_occlusion_tolerance: float = 0.15
    virtual_site_distances: tuple = (1.0, 0.5, 1.5)
    virtual_max_site_distance: float = 2.0

    # Progress monitoring and evidence-aware persistence.
    progress_window: int = 20
    min_track_steps: int = 12
    min_geometry_gain: float = 0.05   # m^2
    min_evidence_gain: float = 0.01   # m^2-equivalent accumulated evidence
    approach_progress: float = 0.15   # m reduction toward frontier
    min_displacement: float = 0.25    # m along tracked direction
    direction_assoc_distance: float = 0.75
    direction_assoc_angle_deg: float = 35.0
    release_cooldown: int = 30
    boundary_advance_min: float = 0.20
    sector_radius: float = 6.0
    sector_half_angle_deg: float = 45.0

    # Minimal multi-instance memory/reporting.
    instance_confirm_views: int = 2
    instance_association_distance: float = 1.0
    instance_overlap_distance: float = 0.25
    instance_min_overlap: float = 0.20
    instance_ambiguous_margin: float = 0.15
    instance_max_points: int = 20000
    instance_lost_after: int = 25

    def __post_init__(self):
        if self.mode not in ("active", "shadow"):
            raise ValueError("mode must be active or shadow")
        if self.selection not in ("original", "evidence"):
            raise ValueError("selection")
        if self.persistence not in ("original", "progress"):
            raise ValueError("persistence")
        if self.evidence not in ("off", "binary", "maximum", "accumulated"):
            raise ValueError("evidence")
        for name in (
            "n_bands", "pixel_stride", "virtual_pixel_bin", "progress_window",
            "min_track_steps", "release_cooldown", "instance_confirm_views",
            "instance_max_points", "instance_lost_after",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(name)
        for name in (
            "far_fraction", "view_translation", "view_rotation_deg",
            "tau_repeat", "min_open_unknown", "virtual_far_fraction",
            "virtual_occlusion_tolerance", "virtual_max_site_distance",
            "approach_progress", "min_displacement", "direction_assoc_distance",
            "direction_assoc_angle_deg", "sector_radius", "sector_half_angle_deg",
            "instance_association_distance", "instance_overlap_distance",
            "instance_min_overlap", "instance_ambiguous_margin",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name)
        if not 0.5 <= self.far_fraction <= 1 or not 0.5 <= self.virtual_far_fraction <= 1:
            raise ValueError("far_fraction")
        if not 0 < self.tau_repeat <= 1 or not 0 < self.instance_min_overlap <= 1:
            raise ValueError("threshold")
        if self.min_geometry_gain < 0 or self.min_evidence_gain < 0:
            raise ValueError("gain threshold")
        object.__setattr__(self, "virtual_site_distances",
                           tuple(float(x) for x in self.virtual_site_distances))
        if not self.virtual_site_distances or any(x <= 0 for x in self.virtual_site_distances):
            raise ValueError("virtual_site_distances")
        object.__setattr__(self, "view_rotation_deg", float(self.view_rotation_deg))
        object.__setattr__(self, "direction_assoc_angle_deg", float(self.direction_assoc_angle_deg))
        object.__setattr__(self, "sector_half_angle_deg", float(self.sector_half_angle_deg))

    @property
    def view_rotation(self):
        return float(np.deg2rad(self.view_rotation_deg))

    @property
    def direction_assoc_angle(self):
        return float(np.deg2rad(self.direction_assoc_angle_deg))

    @property
    def sector_half_angle(self):
        return float(np.deg2rad(self.sector_half_angle_deg))

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        if "virtual_site_distances" in values:
            values["virtual_site_distances"] = tuple(values["virtual_site_distances"])
        return cls(**values)

    @classmethod
    def from_env(cls):
        filename = os.environ.get("SEARCH_V2_CONFIG")
        if not filename:
            return None
        path = Path(filename)
        values = json.loads(path.read_text())
        if "settings" in values and isinstance(values["settings"], dict):
            values = values["settings"]
        return cls.from_dict(values)
