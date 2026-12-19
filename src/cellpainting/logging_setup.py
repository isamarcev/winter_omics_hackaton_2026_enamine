"""Logging configuration.

The package never prints. Modules call ``logging.getLogger(__name__)`` and the
CLI decides where the records go.
"""

import logging
import sys

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)-28s %(message)s"
TIME_FORMAT = "%H:%M:%S"


def configure_logging(verbose: bool = False) -> None:
    """Send structured records to stderr.

    Args:
        verbose: emit DEBUG records as well as INFO and above.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, TIME_FORMAT))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
