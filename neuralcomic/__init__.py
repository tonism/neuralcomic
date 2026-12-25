"""Neural Comic: a local, model-driven interactive story."""

import logging

logging.getLogger(__name__).addHandler(logging.NullHandler())

# Build N is release 1.N.0. The patch stays 0 until a hotfix.
__build__ = 7
__version__ = f"1.{__build__}.0"
