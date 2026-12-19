"""Where real datasets live, and how to fetch them.

Nothing here is stored in the repository. `gatedphys download <name>` puts
the files under the data root, `$GATEDPHYS_DATA` (default
`~/data/gatedphys`). The CML datasets are built from their archives by the
study in `examples/cml_icassp` and read from `$CML_DATA_ROOT` (default
`~/data/cml`).

| name | source | license | size |
|---|---|---|---|
| nasa_battery | NASA Ames PCoE Li-ion battery aging, cells B0005, B0006, B0007, B0018 | US government work, public domain | 56 MB |
| surfrad | NOAA GML SURFRAD, Table Mountain (Boulder, CO), 1-min, 2019-2020 | US government work, public domain | 246 MB (731 daily files) |
| cml_openmesh | OpenMesh NYC commercial microwave links v1, Zenodo 10.5281/zenodo.15287692, gauges from the OpenMesh reader (drorjac/OpenMesh) | CC BY 4.0 | 14 MB archive, 15 MB derived |
| cml_openmrg | OpenMRG Gothenburg links and city gauges, Zenodo 10.5281/zenodo.6673750 | CC BY-SA 4.0 | 73 MB derived |
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .utils import get_logger

log = get_logger("datasets")


def data_root() -> Path:
    return Path(os.environ.get("GATEDPHYS_DATA", "~/data/gatedphys")).expanduser()


def cml_root() -> Path:
    return Path(os.environ.get("CML_DATA_ROOT", "~/data/cml")).expanduser()


def cache_dir() -> Path:
    p = Path(os.environ.get("GATEDPHYS_CACHE", "~/.cache/gatedphys")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass(frozen=True)
class Source:
    name: str
    description: str
    license: str
    size: str
    urls: tuple[str, ...]


# The NASA PCoE download (https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip)
# answered 403 when this was written; the four .mat files are taken from a
# public GitHub copy, pinned to a commit. Their structure matches the NASA
# release; they were not checked against NASA checksums (none are published).
_NASA_MIRROR = (
    "https://raw.githubusercontent.com/XiuzeZhou/RUL/26f12968ffece1e14873273841889982af8135d5/datasets/NASA/"
)
NASA_CELLS = ("B0005", "B0006", "B0007", "B0018")

SOURCES = {
    "nasa_battery": Source(
        "nasa_battery",
        "NASA Ames PCoE Li-ion battery aging (Saha and Goebel 2007), 18650 cells at 24 C, "
        "discharged at 2 A to 2.7, 2.5, 2.2 and 2.5 V.",
        "US government work, public domain",
        "56 MB",
        tuple(_NASA_MIRROR + f"{c}.mat" for c in NASA_CELLS),
    ),
    "surfrad": Source(
        "surfrad",
        "NOAA GML SURFRAD Table Mountain (Boulder, CO) 1-min radiation and meteorology, 2019-2020.",
        "US government work, public domain",
        "246 MB (731 daily files)",
        tuple(
            f"https://gml.noaa.gov/aftp/data/radiation/surfrad/Boulder_CO/{y}/tbl{y % 100:02d}{d:03d}.dat"
            for y in (2019, 2020)
            for d in range(1, 367 if y == 2020 else 366)
        ),
    ),
}


def download(name: str, force: bool = False) -> Path:
    """Fetch dataset `name` into the data root; files already there are kept."""
    src = SOURCES[name]
    out = data_root() / name
    if name == "surfrad":
        out = out / "tbl"
    out.mkdir(parents=True, exist_ok=True)
    for url in src.urls:
        dest = out / url.rsplit("/", 1)[1]
        if dest.exists() and dest.stat().st_size > 0 and not force:
            continue
        log.warning("downloading %s", url)
        try:
            urllib.request.urlretrieve(url, dest)
        except OSError as e:  # one missing day should not stop the rest
            log.warning("failed: %s (%s)", url, e)
            dest.unlink(missing_ok=True)
    return out
