#!/usr/bin/env python3
"""Validate inference checkpoint weights, token IDs, and chat templates."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.export_hf_model import verify_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_checkpoint(args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
