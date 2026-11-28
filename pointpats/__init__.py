import contextlib
from importlib.metadata import PackageNotFoundError, version

from .centrography import *
from .distance_statistics import *
from .kde import *
from .pointpattern import PointPattern
from .process import *
from .quadrat_statistics import *
from .spacetime import *
from .window import Window, as_window, poly_from_bbox, to_ccf

with contextlib.suppress(PackageNotFoundError):
    __version__ = version("pointpats")
