# Repository Workspace Rules (`vlfm_ours`)

All human contributors and AI coding agents MUST follow these structural guardrails to keep the RGB VLFM Detect & Explore repository minimal and clean.

## 1. Whitelisted Top-Level Directories
Only the following top-level directories are allowed at repository root:
- `config/` — Active Hydra/experiment configurations
- `data/` — Dataset symlinks (HM3D, etc.) — never modify or delete
- `docker/` — Container definitions
- `docs/` — Design notes, historical baseline summary, changelog (`UPDATE.md`)
- `results/` — Experiment outputs (`active/`, `fixtures/`, `README.md` ONLY — no flat experiment folders, no bloating `archive/`)
- `runtime/` — Ephemeral runtime artifacts (`logs/`, `cache/`, `lockfiles/` ONLY)
- `scripts/` — Operational scripts (`servers/`, `eval/`, `audit/` ONLY)
- `tests/` — Single unified test directory (unit, regression, and layout guard tests)
- `thermal_sim/` — Teammate thermal/human-insertion assets (untouched)
- `third_party/` — Vendored external dependencies
- `vlfm/` — Active core RGB Python package (MUST NOT contain deprecated packages: `bamos`, `search_v2`, `lidar`, `lidar_b`, `search`, `predictive_exploration`, `semexp_env`)
- `weights` — Pretrained model weight symlink — never modify or delete

## 2. Allowed Root Files
Only `AGENTS.md`, `CLAUDE.md` (symlink -> `AGENTS.md`), `README.md`, `LICENSE`, `pyproject.toml`, `setup.py`, `.gitignore`, `.pre-commit-config.yaml` are allowed at root. All other `.md` docs live in `docs/`.

## 3. Lean Output Contract
Every paired experiment under `results/active/<exp_name>/` MUST write ONLY canonical lean files:
- `manifest.json`, `summary.json`, `episodes.csv`, `recall_curves.csv`, and typical replay `videos/*.mp4`.
- Raw per-step dumps / verbose debug logs are OFF by default (`--save-debug` defaults to `False`).
- Runtime logs MUST write to `runtime/logs/<exp_name>.log` (no loose `.log`, `.zip`, or `.bak` files anywhere).

## 4. Automated Enforcement
`tests/test_repo_layout.py` enforces these rules automatically on every test run.
