"""Build the unified dataset. Run scripts/download_data.py first.

Usage (from the repository root):

    python scripts/build_dataset.py configs/data/data-v1.yaml
"""

import sys

from hieroglyph.data.build import main

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
