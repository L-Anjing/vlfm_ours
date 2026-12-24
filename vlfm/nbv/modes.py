"""Single public registry of active RGB exploration modes."""
from enum import Enum
from typing import Tuple


class ExplorationMode(str, Enum):
    VLFM = "vlfm"
    GEO_NBV = "geo_nbv"
    SPATIALNAV_STYLE = "spatialnav_style"
    MARGINAL_SEARCH = "marginal_search"
    SEARCH_VERIFY_FULL = "search_verify_full"


PUBLIC_EXPLORATION_MODES: Tuple[str, ...] = tuple(m.value for m in ExplorationMode)
