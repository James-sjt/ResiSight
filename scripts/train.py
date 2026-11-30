#!/usr/bin/env python3
"""Train the ResiSight decoder LoRA (run with torchrun, one process per GPU).

Example:
    torchrun --nproc_per_node=8 scripts/train.py --config configs/resisight_multibudget.yaml
    torchrun --nproc_per_node=8 scripts/train.py --config configs/resisight_multibudget.yaml \
        --resume outputs/resisight-multibudget/checkpoint-00001000
"""

from __future__ import annotations

import argparse
import json

from resisight.config import load_config
from resisight.training import train_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], help="Override a value, e.g. training.output_dir=...")
    parser.add_argument("--resume", default=None, help="Checkpoint directory to resume from")
    args = parser.parse_args()
    result = train_from_config(load_config(args.config, args.set), resume_from=args.resume)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
