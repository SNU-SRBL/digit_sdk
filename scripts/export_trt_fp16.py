#!/usr/bin/env python3
"""Low-level DIGIT TensorRT exporter for temporary staging directories."""

import sys
from pathlib import Path


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from digit_sdk import engine_export


def __getattr__(name):
    return getattr(engine_export, name)


if __name__ == "__main__":
    raise SystemExit(engine_export.main())
