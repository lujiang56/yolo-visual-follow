"""Command-line entry point.

Usage::

    python main.py                     # run with the defaults
    python main.py --dry-run --no-show # headless check that the pipeline works
    python main.py --help              # all options
"""
from app.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
