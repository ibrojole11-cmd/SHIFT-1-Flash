from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import ModelConfig
from training.resources import inspect_resources


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect accelerator, RAM, disk, and training memory estimates")
    parser.add_argument("--config", required=True, help="configuration JSON")
    parser.add_argument("--out", default="checkpoints", help="output directory used for disk availability")
    parser.add_argument("--batch-size", type=int, help="override micro-batch size for memory estimate")
    args = parser.parse_args()
    payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
    config = ModelConfig(**payload["model"])
    batch_size = args.batch_size or int(payload["training"]["batch_size"])
    print(json.dumps(inspect_resources(config, batch_size, args.out), indent=2))


if __name__ == "__main__":
    main()
