"""Geospatial coordinate helpers (WGS84 <-> EPSG:3857) with accurate ground-meter scaling."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

ORIGIN_SHIFT = 20037508.342789244


def lonlat_to_3857(lon: float, lat: float) -> Tuple[float, float]:
    """Convert WGS84 (lon, lat) degrees to Web Mercator (x, y) meters."""
    x = lon * ORIGIN_SHIFT / 180.0
    lat_clamped = max(min(lat, 85.05112878), -85.05112878)
    y = math.log(math.tan((90.0 + lat_clamped) * math.pi / 360.0)) / (math.pi / 180.0)
    y = y * ORIGIN_SHIFT / 180.0
    return x, y


def epsg3857_to_lonlat(x: float, y: float) -> Tuple[float, float]:
    """Convert Web Mercator (x, y) meters to WGS84 (lon, lat) degrees."""
    lon = (x / ORIGIN_SHIFT) * 180.0
    lat = (y / ORIGIN_SHIFT) * 180.0
    lat = 180.0 / math.pi * (2.0 * math.atan(math.exp(lat * math.pi / 180.0)) - math.pi / 2.0)
    return lon, lat


def ground_to_mercator_scale(lat: float) -> float:
    """Web Mercator units per true ground meter at latitude `lat`."""
    return 1.0 / math.cos(math.radians(lat))


@dataclass(frozen=True)
class BBox3857:
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    center_lat: float
    center_lon: float
    ground_width_m: float
    ground_height_m: float

    @classmethod
    def from_center(cls, lat: float, lon: float, half_size_m: float) -> "BBox3857":
        cx, cy = lonlat_to_3857(lon, lat)
        half_merc = half_size_m * ground_to_mercator_scale(lat)
        return cls(
            xmin=cx - half_merc,
            ymin=cy - half_merc,
            xmax=cx + half_merc,
            ymax=cy + half_merc,
            center_lat=lat,
            center_lon=lon,
            ground_width_m=half_size_m * 2.0,
            ground_height_m=half_size_m * 2.0,
        )

    def to_wgs84_bounds(self) -> Tuple[float, float, float, float]:
        """Return (south_lat, west_lon, north_lat, east_lon)."""
        west, south = epsg3857_to_lonlat(self.xmin, self.ymin)
        east, north = epsg3857_to_lonlat(self.xmax, self.ymax)
        return south, west, north, east

    def as_arcgis_str(self) -> str:
        return f"{self.xmin:.3f},{self.ymin:.3f},{self.xmax:.3f},{self.ymax:.3f}"

    def lonlat_to_pixel(self, lon: float, lat: float, width: int, height: int) -> Tuple[float, float]:
        x, y = lonlat_to_3857(lon, lat)
        px = (x - self.xmin) / (self.xmax - self.xmin) * width
        py = (self.ymax - y) / (self.ymax - self.ymin) * height
        return px, py

    def pixel_to_lonlat(self, px: float, py: float, width: int, height: int) -> Tuple[float, float]:
        x = self.xmin + (px / width) * (self.xmax - self.xmin)
        y = self.ymax - (py / height) * (self.ymax - self.ymin)
        return epsg3857_to_lonlat(x, y)

    def sub_bbox(self, x0_frac: float, y0_frac: float, x1_frac: float, y1_frac: float) -> "BBox3857":
        """Create sub-bbox from top-left image fractions (y=0 is north/top, y=1 is south/bottom)."""
        dx = self.xmax - self.xmin
        dy = self.ymax - self.ymin
        sub_xmin = self.xmin + x0_frac * dx
        sub_xmax = self.xmin + x1_frac * dx
        sub_ymax = self.ymax - y0_frac * dy
        sub_ymin = self.ymax - y1_frac * dy
        clon, clat = epsg3857_to_lonlat((sub_xmin + sub_xmax) / 2.0, (sub_ymin + sub_ymax) / 2.0)
        return BBox3857(
            xmin=sub_xmin,
            ymin=sub_ymin,
            xmax=sub_xmax,
            ymax=sub_ymax,
            center_lat=clat,
            center_lon=clon,
            ground_width_m=self.ground_width_m * (x1_frac - x0_frac),
            ground_height_m=self.ground_height_m * (y1_frac - y0_frac),
        )
