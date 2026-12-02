"""Unified project entry point: `uv run python main.py <info|qa|mosaic|features|dataset|extract-dino|train|infer|benchmark>`."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from bnuz_hsi.cli import main

if __name__ == "__main__":
    main()
