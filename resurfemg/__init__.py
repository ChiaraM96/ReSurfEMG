# Import the subpackages
import logging

from resurfemg import (  # noqa: F401
    cli,
    data_connector,
    helper_functions,
    pipelines,
    postprocessing,
    preprocessing,
)
from resurfemg.__version__ import __version__  # noqa: F401

logger = logging.getLogger(__name__)
logging.getLogger(__name__).addHandler(logging.NullHandler())
