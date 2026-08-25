"""Deprecated alias for assemble_yolo_dataset.py (CVAT/COCO export path).

Kept so existing shell history (`python -m facings.data.convert_cvat_to_yolo
--cvat-export ...`) still resolves. The real implementation -- which now also
handles pseudo-label directories -- lives in assemble_yolo_dataset.py.
"""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cvat-export", dest="source", required=True)
    args, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0], "--source", args.source, "--source-format", "coco", *rest]

    from facings.data.assemble_yolo_dataset import main as assemble_main
    assemble_main()


if __name__ == "__main__":
    main()
