"""Module entrypoint for `python -m cch_lab`."""

import sys

from cch_lab.cli import main

if __name__ == "__main__":
    sys.exit(main())
