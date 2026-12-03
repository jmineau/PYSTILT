"""Footprints and grid exits for the PARIS export's tests."""

import numpy as np
import pandas as pd
import xarray as xr

from stilt.footprint._paris import _particle_locations

RELEASE_TIME = pd.Timestamp("2024-01-15 18:00")
RELEASE_ID = "202401151800_-111.85_40.77_5"


def layered(hours_back, *, dim="time", lat=(40.5, 41.5), lon=(-112.5, -111.5)):
    """A footprint with a layer starting each of *hours_back* hours before the release time; its value is that number."""
    hours_back = sorted(hours_back, reverse=True)  # layers in time order
    starts = RELEASE_TIME - pd.to_timedelta(hours_back, unit="h")
    values = np.array(hours_back, dtype=float)[:, None, None] * np.ones(
        (1, len(lat), len(lon))
    )
    return xr.DataArray(
        values,
        dims=(dim, "lat", "lon"),
        coords={"time": (dim, starts), "lat": list(lat), "lon": list(lon)},
    ).assign_coords(release=RELEASE_ID)


LON = (-112.5, -111.5, -110.5, -109.5)
LAT = (40.5, 41.5, 42.5)


def exits_table(rows):
    """A table of grid exits from (particle, edge, lon, lat, zagl) tuples."""
    return pd.DataFrame(rows, columns=["particle", "edge", "lon", "lat", "zagl"])


def locations(exits, n_particles, lat=LAT, lon=LON):
    """The particle_locations variables of *exits* on a grid of *lat* by *lon* centers, as a dataset."""
    variables = _particle_locations(exits, n_particles, np.array(lat), np.array(lon))
    return xr.Dataset(variables, coords={"latitude": list(lat), "longitude": list(lon)})
