"""Independent Bernoulli existence; BAMOS likelihood adaptation, see LICENSE.BAMOS."""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import numpy as np
from .observation_adapter import ObservationDeduplicator


@dataclass(frozen=True)
class ObjectBayesConfig:
    mode: str = 'baseline'
    prior: float = .3
    detection_probability: float = .8
    false_association_probability: float = .05
    tau_accept: float = .7
    tau_reject: float = .2
    min_visibility: float = .25
    association_distance: float = 1.0
    overlap_distance: float = .25
    min_overlap: float = .15
    dedup_distance: float = .25
    dedup_angle: float = np.pi / 12
    log_odds_limit: float = 8.0
    negative_updates: bool = True
    geometry_only: bool = False

    def __post_init__(self):
        if self.geometry_only and (self.negative_updates or self.mode != 'bayes_active'):
            raise ValueError('Geometry-only requires active selection and no negative updates')
        if self.mode not in ('baseline', 'bayes_shadow', 'bayes_active'): raise ValueError('mode')
        if not 0 < self.prior < 1 or not 0 < self.tau_reject < self.tau_accept < 1: raise ValueError('thresholds')
        if not 0 < self.false_association_probability < self.detection_probability < 1: raise ValueError('PD/PF')
        for name in ('min_visibility', 'min_overlap'):
            if not 0 < getattr(self, name) <= 1: raise ValueError(name)
        for name in ('association_distance', 'overlap_distance', 'dedup_distance', 'dedup_angle', 'log_odds_limit'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0: raise ValueError(name)

    @classmethod
    def from_env(cls):
        file = os.environ.get('OBJECT_BAYES_CONFIG')
        values = json.loads(Path(file).read_text()) if file else {}
        if 'OBJECT_BAYES_MODE' in os.environ: values['mode'] = os.environ['OBJECT_BAYES_MODE']
        return cls(**values)


@dataclass
class ObjectHypothesis:
    hypothesis_id: int
    category: str
    point_cloud: np.ndarray
    existence_log_odds: float
    positive_observation_count: int = 0
    negative_observation_count: int = 0
    last_observation_pose: object = None
    last_observation_frame: int = -1
    status: str = 'tentative'
    dedup: object = None
    position_map: object = None

    @property
    def existence_probability(self):
        return float(1 / (1 + np.exp(-self.existence_log_odds)))

    @property
    def position_mean(self):
        return self.point_cloud[:, :3].mean(axis=0)

    @property
    def position_uncertainty(self):
        return np.var(self.point_cloud[:, :3], axis=0).tolist()

    def apply_evidence(self, positive, pd, pf, config):
        """Only called after the shared validity, association and deduplication gates."""
        if not config.geometry_only:
            return self.update(positive, pd, pf, config)
        if not positive:
            raise ValueError('Geometry-only must skip negative evidence before deduplication')
        self.positive_observation_count += 1
        self.status = 'accepted'
        return None, None

    def update(self, positive, pd, pf, config):
        if not 0 < pd < 1 or not 0 < pf < 1: raise ValueError('likelihood')
        before = self.existence_probability
        delta = np.log(pd / pf) if positive else np.log1p(-pd) - np.log1p(-pf)
        self.existence_log_odds = float(np.clip(self.existence_log_odds + delta,
                                               -config.log_odds_limit, config.log_odds_limit))
        if positive: self.positive_observation_count += 1
        else: self.negative_observation_count += 1
        if self.existence_probability >= config.tau_accept: self.status = 'accepted'
        elif self.existence_probability <= config.tau_reject: self.status = 'rejected'
        return before, self.existence_probability
