"""Repository asset locations, independent of the process working directory."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = PROJECT_ROOT / "weights"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
RUNTIME_DIR = PROJECT_ROOT / "runtime"
