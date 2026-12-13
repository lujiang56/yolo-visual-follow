"""Legacy entry point kept for backwards compatibility.

The original single-file implementation lived here.  It has been refactored
into the :mod:`app` package; ``test1.py`` now simply forwards to it so that
``python test1.py ...`` keeps working.

See ``main.py`` for the documented entry point.
"""
from app.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
