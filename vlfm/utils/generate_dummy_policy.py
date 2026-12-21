# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import torch

from vlfm.paths import PROJECT_ROOT, WEIGHTS_DIR
from vlfm.run import get_config


def save_dummy_policy(filename: str) -> None:
    # Save a dummy state_dict using torch.save
    config = get_config(str(PROJECT_ROOT / "config/experiments/vlfm_objectnav_hm3d.yaml"))
    dummy_dict = {
        "config": config,
        "extra_state": {"step": 0},
        "state_dict": {},
    }

    torch.save(dummy_dict, filename)


if __name__ == "__main__":
    destination = WEIGHTS_DIR / "vlfm/dummy_policy.pth"
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_dummy_policy(str(destination))
    print("Dummy policy weights saved to weights/vlfm/dummy_policy.pth")
