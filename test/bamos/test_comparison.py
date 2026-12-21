"""Prevent incomplete or confounded runs from becoming paired results."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import yaml

spec = importlib.util.spec_from_file_location(
    'comparison', Path(__file__).resolve().parents[2] / 'scripts/compare_bamos_results.py')
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directories = {}
        for mode in ('baseline', 'shadow', 'active'):
            root = Path(self.temp.name) / mode
            (root / 'hydra/.hydra').mkdir(parents=True)
            self.directories[mode] = root
            (root / 'COMPLETED.json').write_text(json.dumps({'status': 'completed'}))
            metadata = dict.fromkeys(('python', 'torch', 'cuda_build', 'policy', 'pointnav_weights'), 'fixed')
            metadata['model_ports'] = {'SAM_PORT': '12283'}
            metadata['bamos'] = {'mode': mode, 'enabled': mode != 'baseline',
                                 'information_gain_enabled': mode != 'baseline',
                                 'random_seed': 100, 'miss_injection_rate': .4}
            (root / 'run_metadata.json').write_text(json.dumps(metadata))
            config = {'habitat': {'seed': 100, 'dataset': 'fixture'},
                      'habitat_baselines': {'test_episode_count': 1, 'video_dir': str(root / 'video')}}
            (root / 'hydra/.hydra/config.yaml').write_text(yaml.safe_dump(config))
            episode = {'scene_id': 'scene', 'episode_id': '0', 'seed': 100, 'mode': mode}
            (root / 'episodes.jsonl').write_text(json.dumps(episode) + '\n')

    def test_accepts_isolated_output_paths(self):
        comparison.validate_runs(self.directories)

    def test_rejects_incomplete_run(self):
        (self.directories['active'] / 'COMPLETED.json').unlink()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            comparison.validate_runs(self.directories)

    def test_rejects_detector_and_injection_changes(self):
        path = self.directories['active'] / 'run_metadata.json'
        original = json.loads(path.read_text())
        for field in ('model_ports', 'bamos'):
            metadata = copy.deepcopy(original)
            if field == 'model_ports':
                metadata[field]['SAM_PORT'] = '9999'
            else:
                metadata[field]['miss_injection_rate'] = .2
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'configurations differ'):
                comparison.validate_runs(self.directories)

    def test_rejects_short_run_even_with_completion_marker(self):
        path = self.directories['active'] / 'hydra/.hydra/config.yaml'
        config = yaml.safe_load(path.read_text())
        config['habitat_baselines']['test_episode_count'] = 5
        path.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, 'episode count mismatch'):
            comparison.validate_runs(self.directories)

    def test_rejects_changed_simulation_config(self):
        path = self.directories['shadow'] / 'hydra/.hydra/config.yaml'
        config = yaml.safe_load(path.read_text())
        config['habitat']['dataset'] = 'different'
        path.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, 'configurations differ'):
            comparison.validate_runs(self.directories)
