"""All paper tables and figures -> publication/ (CFD part from data/v2 and cfd/, ROM part from results)."""
from _common import show  # noqa: F401  (puts the package on the path)

from rae_rom.paper import cfd, rom

cfd.build()
rom.build()
