"""Automated repository layout guard enforcing AGENTS.md workspace rules."""
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_ROOT_DIRS = {
    ".git",
    ".github",
    "config",
    "data",
    "docker",
    "docs",
    "results",
    "runtime",
    "scripts",
    "tests",
    "thermal_sim",
    "third_party",
    "vlfm",
    "weights",
}

ALLOWED_ROOT_FILES = {
    "AGENTS.md",
    "CLAUDE.md",
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "setup.py",
    ".gitignore",
    ".pre-commit-config.yaml",
}

ALLOWED_SCRIPTS_SUBDIRS = {"servers", "eval", "audit", "__pycache__"}
ALLOWED_RESULTS_ENTRIES = {"active", "fixtures", "README.md"}
FORBIDDEN_VLFM_PACKAGES = {
    "bamos",
    "search_v2",
    "lidar",
    "lidar_b",
    "search",
    "predictive_exploration",
    "semexp_env",
}


class TestRepoLayout(unittest.TestCase):
    def test_method_changelog_newest_first(self) -> None:
        from datetime import date

        lines = (REPO_ROOT / "docs/UPDATE.md").read_text().splitlines()
        dates = [date.fromisoformat(line[3:]) for line in lines if line.startswith("## ")]
        self.assertTrue(dates)
        self.assertEqual(dates, sorted(set(dates), reverse=True))

    def test_root_directories_and_files_whitelisted(self) -> None:
        bad_dirs, bad_files = [], []
        for entry in REPO_ROOT.iterdir():
            name = entry.name
            if entry.is_dir():
                if name not in ALLOWED_ROOT_DIRS:
                    bad_dirs.append(name)
            else:
                if name not in ALLOWED_ROOT_FILES:
                    bad_files.append(name)
        self.assertEqual(bad_dirs, [], f"Unexpected top-level directories: {bad_dirs}")
        self.assertEqual(bad_files, [], f"Unexpected root files: {bad_files}")

    def test_no_singular_test_directory(self) -> None:
        self.assertFalse((REPO_ROOT / "test").exists(), "Duplicate 'test/' directory must not exist; use 'tests/'")

    def test_results_only_active_fixtures_and_readme(self) -> None:
        res_dir = REPO_ROOT / "results"
        if res_dir.exists():
            bad = [p.name for p in res_dir.iterdir() if p.name not in ALLOWED_RESULTS_ENTRIES]
            self.assertEqual(bad, [], f"Unexpected entries in results/ (allowed: active, fixtures, README.md): {bad}")

    def test_results_active_uses_three_level_hierarchy(self) -> None:
        """Individual method runs must live at results/active/<exp_group_date>/<method_name>/."""
        active_dir = REPO_ROOT / "results" / "active"
        if not active_dir.exists():
            return
        # Temporary allowlist only for directories actively read by an in-flight process
        in_flight_allow = {"expected_area_reobs_uniform"}
        flat_runs = []
        for entry in active_dir.iterdir():
            if not entry.is_dir() or entry.name in in_flight_allow:
                continue
            if (entry / "episodes").is_dir() or (entry / "episodes_summary.jsonl").is_file():
                flat_runs.append(entry.name)
        self.assertEqual(
            flat_runs,
            [],
            f"Flat level-2 method run directories found under results/active/ "
            f"(must be results/active/<experiment_name>_<YYYY-MM-DD>/<method_name>/): {flat_runs}",
        )

    def test_vlfm_has_no_deprecated_packages(self) -> None:
        vlfm_dir = REPO_ROOT / "vlfm"
        present = [p.name for p in vlfm_dir.iterdir() if p.is_dir() and p.name in FORBIDDEN_VLFM_PACKAGES]
        self.assertEqual(present, [], f"Deprecated packages found in vlfm/: {present}")

    def test_no_loose_logs_in_runtime(self) -> None:
        runtime_dir = REPO_ROOT / "runtime"
        if runtime_dir.exists():
            loose_logs = [p.name for p in runtime_dir.iterdir() if p.is_file() and p.suffix == ".log"]
            self.assertEqual(loose_logs, [], f"Loose .log files under runtime/: {loose_logs}")

    def test_scripts_only_in_canonical_subdirs(self) -> None:
        scripts_dir = REPO_ROOT / "scripts"
        loose_scripts = [p.name for p in scripts_dir.iterdir() if p.is_file() and p.suffix in (".py", ".sh")]
        bad_subdirs = [p.name for p in scripts_dir.iterdir() if p.is_dir() and p.name not in ALLOWED_SCRIPTS_SUBDIRS]
        self.assertEqual(loose_scripts, [], f"Loose scripts directly under scripts/: {loose_scripts}")
        self.assertEqual(bad_subdirs, [], f"Unexpected subdirectories under scripts/: {bad_subdirs}")


if __name__ == "__main__":
    unittest.main()
