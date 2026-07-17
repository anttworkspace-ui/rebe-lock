"""Config system: moi nguong doc tu guardian.yaml, khong hardcode.

Dung:
    from guardian.config.loader import CFG
    CFG.planning.t0
    CFG["safety_kernel"]["confidence_floor"]

Cho phep override khi test/calibrate:
    load_config(path="my_tuning.yaml")
"""
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).with_name("guardian.yaml")


class Node(dict):
    """dict cho phep truy cap kieu thuoc tinh, de doc trong code."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Node(v) if isinstance(v, dict) else v


def load_config(path: str | Path = DEFAULT_PATH) -> Node:
    with open(path, "r", encoding="utf-8") as f:
        return Node(yaml.safe_load(f))


CFG = load_config()
