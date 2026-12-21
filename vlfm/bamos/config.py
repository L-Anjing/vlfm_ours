from dataclasses import dataclass
from pathlib import Path
import json
import math
import os


@dataclass(frozen=True)
class BamosConfig:
    enabled: bool = True
    mode: str = 'shadow'
    detection_probability: float = 0.5
    false_positive_probability: float = 0.01
    belief_resolution: float = 0.5
    prior_sigma: float = 15.0
    observation_deduplication: bool = True
    dedup_distance: float = 0.25
    dedup_angle: float = 0.2617993877991494
    information_gain_enabled: bool = False
    fusion_lambda: float = 0.3
    miss_injection_rate: float = 0.0
    random_seed: int = 100
    target_height: float = 0.8
    positive_sigma: float = 0.75
    snapshot_interval: int = 25

    def __post_init__(self):
        if self.mode not in ('baseline', 'shadow', 'active'):
            raise ValueError('mode must be baseline, shadow or active')
        for name in ('detection_probability', 'false_positive_probability', 'fusion_lambda', 'miss_injection_rate'):
            if not 0 <= getattr(self, name) <= 1: raise ValueError(name)
        for name in ('belief_resolution', 'prior_sigma', 'dedup_distance', 'dedup_angle', 'positive_sigma'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0: raise ValueError(name)
        if self.snapshot_interval < 1: raise ValueError('snapshot_interval')
        if self.enabled and self.mode == 'active' and not self.information_gain_enabled:
            raise ValueError('enabled active mode requires information gain')

    @classmethod
    def from_env(cls):
        filename = os.environ.get('BAMOS_CONFIG')
        values = json.loads(Path(filename).read_text()) if filename else {'enabled': False, 'mode': 'baseline'}
        if 'BAMOS_MODE' in os.environ: values['mode'] = os.environ['BAMOS_MODE']
        if 'BAMOS_SEED' in os.environ: values['random_seed'] = int(os.environ['BAMOS_SEED'])
        if 'BAMOS_MISS_RATE' in os.environ: values['miss_injection_rate'] = float(os.environ['BAMOS_MISS_RATE'])
        return cls(**values)
