#!/usr/bin/env python3
"""Extract the frozen-feature cache (run with torchrun, one process per GPU).

Example:
    torchrun --nproc_per_node=8 scripts/build_cache.py --config configs/resisight_multibudget.yaml
"""

from __future__ import annotations

import argparse
import json

from resisight.config import load_config
from resisight.data.cache_builder import build_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], help="Override a value, e.g. data.cache.root=...")
    args = parser.parse_args()
    print(json.dumps(build_cache(load_config(args.config, args.set)), indent=2), flush=True)


if __name__ == "__main__":
    main()
