from __future__ import annotations

import math
import re
import numpy as np

import pandas as pd
import geopandas as gpd
import warnings
import math
import httpx
from pathlib import Path
import tempfile
import subprocess
import shutil
import json
from io import BytesIO

import folium
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TABLEAU_COLORS
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon, Rectangle
from pyproj import Transformer
from datetime import date
from PIL import Image
from shapely import wkt as shapely_wkt

from naturecubepy.schema import IUCN_CATEGORY_BY_KEY, IUCN_CATEGORY_ORDER


# ---------------------------------------------------------------------------
# COLORS
# ---------------------------------------------------------------------------

SENSOR_COLORS = {
    "Camera": "#AEF8C1",
    "Bioacoustic": "#DDA0DD",  # document plum / pink (same as Aves)
    "eDNA": "#67ECB5",
}
# Fixed marker areas for the combined multi-sensor map so colocated
# sensors remain visible as nested circles (draw larger types first).
SENSOR_MARKER_SIZES = {
    "Camera": 170,
    "Bioacoustic": 78,
    "eDNA": 115,
}

# Core Okala palette.
CORE_PALETTE = [
    "#093939",
    "#AEF7C0",
    "#F8F5E4",
    "#45546A",
    "#67ECB5",
]

# Biodiversity plots palette.
BIODIVERSITY_PALETTE = [
    "#DDA0DD",
    "#304E4F",
    "#F5F5DC",
    "#76EEC6",
]

# Sampled from the Okala lockup; used for station markers so they carry the
# brand mint and stay legible over satellite imagery.
LOGO_MINT = "#AEF8C1"

# Map legend panel: Okala dark teal ground with cream type and mint accents.
PANEL_BG = "#093939"
PANEL_TEXT = "#F8F5E4"
PANEL_ACCENT = "#67ECB5"
PANEL_MUTED = "#A9C6BE"

CLASS_COLORS = {
    "Mammalia": "#304E4F",
    "Aves": "#DDA0DD",
    "Amphibia": "#67ECB5",
    "Reptilia": "#F5F5DC",
    "Actinopterygii": "#45546A",
    "Insecta": "#76EEC6",
    "Unknown": "#C7C7C7",
}

_METHOD_PLOT_LABELS = {
    "camera": "Camera traps",
    "bioacoustic": "Bioacoustics",
    "edna": "eDNA",
}

_METHOD_PLOT_ORDER = ("camera", "bioacoustic", "edna")

IUCN_COLOR_MAP = {
        "Extinct": "#000000",
        "Extinct in the Wild": "#542344",
        "Critically Endangered": "#D81E05",
        "Endangered": "#FC7F3F",
        "Vulnerable": "#F9E814",
        "Near Threatened": "#CCE226",
        "Least Concern": "#60C659",
        "Data Deficient": "#D1D1C6",
        "Not Evaluated": "#FFFFFF",
        "Not Applicable": "#C1B5A5",
}


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------
def add_category_legend(
    ax,
    category_colors,
    *,
    categories=None,
    title="Measurement Type",
    loc="upper right",
    anchor=(1.0, 0.2)
):

    if categories is None:
        categories = category_colors.keys()

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markerfacecolor=category_colors[category],
            markeredgecolor="black",
            markersize=8,
            label=str(category),
        )
        for category in categories
        if category in category_colors
    ]

    legend = ax.legend(
        handles=handles,
        title=title,
        loc=loc,
        frameon=True,
        bbox_to_anchor=anchor,
    )

    ax.add_artist(legend)

    return legend


def add_size_legend(
    ax,
    values,
    size_func,
    *,
    title: str = "Size",
    loc: str = "lower right",
    anchor=(1.0, 0.35),
    color: str = "lightgrey",
    n_breaks: int = 4,
    nice_breaks: bool = True,
):
    """
    Add a marker size legend.

    Parameters
    ----------
    values : array-like
        Raw values (e.g. record_count).
    size_func : callable
        Function mapping value -> marker size.
    """

    values = np.asarray(values)

    if nice_breaks:
        vmax = np.nanmax(values)
        vmin = np.nanmin(values)

        if vmax == vmin:
            values = np.array([vmax])

        else:
            # choose rounding magnitude
            magnitude = 10 ** np.floor(np.log10(vmax))

            # round step to a sensible interval
            step = magnitude / 10

            # create evenly spaced breaks
            values = np.linspace(
                vmin,
                vmax,
                n_breaks,
            )

            # round to nearest step
            values = np.round(values / step) * step

            # remove duplicates
            values = np.unique(values).astype(int)

    handles = [
        plt.scatter(
            [],
            [],
            s=size_func(v),
            facecolor=color,
            edgecolor="black",
        )
        for v in values
    ]

    legend = ax.legend(
        handles,
        [f"{v:,.0f}" for v in values],
        title=title,
        loc=loc,
        frameon=True,
        bbox_to_anchor=anchor,
        scatterpoints=1,
        labelspacing=1.2,
        borderpad=0.8,
        handletextpad=1.0,
    )

    ax.add_artist(legend)

    return legend


def make_size_breaks(
    values,
    *,
    n=3,
):
    """
    Generate sensible legend breaks.

    Examples
    --------
    [5, 120, 850]
    """

    values = np.asarray(values)

    if len(values) == 0:
        return [1]

    return np.unique(
        np.percentile(
            values,
            np.linspace(0, 100, n),
        ).round()
    )


def _nice_tick_step(max_value: float, n_ticks_target: int = 6) -> int:
    """Return a 1-2-5*10^k tick step close to max_value / n_ticks_target."""
    if max_value <= 0:
        return 1
    raw = max_value / max(1, n_ticks_target)
    exponent = int(math.floor(math.log10(raw)))
    base = 10 ** exponent
    scaled = raw / base
    if scaled <= 1:
        nice = 1
    elif scaled <= 2:
        nice = 2
    elif scaled <= 5:
        nice = 5
    else:
        nice = 10
    # int() truncates for sub-1 bases (e.g. max_value=1 → step 0.2), so clamp.
    return max(1, int(round(nice * base)))


def _style_class_axis(
        ax,
        *,
        values: np.ndarray,
        y_label: str,
        panel_letter: str,
        font_family: str = "Arial",
        y_tick_step: int = 0,
        x_label_rotation: float = 45.0,
        y_baseline_pad: float = 0.03,
) -> None:
    """Apply axis formatting to a class bar chart axis."""
    max_val = float(np.nanmax(values)) if len(values) > 0 else 0.0
    if not np.isfinite(max_val):
        max_val = 0.0
    step = y_tick_step if y_tick_step > 0 else _nice_tick_step(max_val)
    if step <= 0:
        step = 1
    y_max = int(np.ceil(max_val / step) * step) if max_val > 0 else step
    # Pad as a fraction of the axis range so y=0 lands at the same height in
    # every panel, whatever each panel's data scale is.
    y_lower_pad = y_max * y_baseline_pad
    ax.set_ylim(-y_lower_pad, y_max)
    ax.set_yticks(np.arange(0, y_max + 1, step))
    ax.spines["left"].set_bounds(0, y_max)

    ax.set_ylabel(y_label, fontfamily=font_family)
    ax.set_xlabel("")
    ax.spines["bottom"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(axis="x", length=0, rotation=x_label_rotation, labelsize=9)
    ax.tick_params(axis="y", labelsize=9)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
        lbl.set_rotation_mode("anchor")
        lbl.set_fontfamily(font_family)
    for lbl in ax.get_yticklabels():
        lbl.set_fontfamily(font_family)

    ax.text(
        -0.12, 1.06, panel_letter,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=14, fontweight="bold",
        fontfamily=font_family,
        clip_on=False,
    )


def _species_series(df: pd.DataFrame) -> pd.Series:
    if "species" in df.columns:
        return df["species"].fillna("").astype(str).str.strip()
    if "label" in df.columns:
        return df["label"].fillna("").astype(str).str.strip()
    return pd.Series(dtype="object")


def _taxonomic_class_series(df: pd.DataFrame) -> pd.Series:
    for col in ["class", "class_", "taxonomic_class", "class_name", "taxon_class"]:
        if col in df.columns:
            out = df[col].fillna("Unknown").astype(str).str.strip()
            return out.mask(out == "", "Unknown")
    return pd.Series(["Unknown"] * len(df), index=df.index, dtype="object")


# ---------------------------------------------------------------------------
# Mapping Helpers
# ---------------------------------------------------------------------------
_WEB_MERCATOR_LIMIT = 20037508.342789244

def _mercator_to_tile(x: float, y: float, zoom: int) -> tuple[int, int]:
    n_tiles = 2**zoom
    tile_x = int(((x + _WEB_MERCATOR_LIMIT) / (2 * _WEB_MERCATOR_LIMIT)) * n_tiles)
    tile_y = int((( _WEB_MERCATOR_LIMIT - y) / (2 * _WEB_MERCATOR_LIMIT)) * n_tiles)
    tile_x = max(0, min(n_tiles - 1, tile_x))
    tile_y = max(0, min(n_tiles - 1, tile_y))
    return tile_x, tile_y


def _tile_bounds(tile_x: int, tile_y: int, zoom: int) -> tuple[float, float, float, float]:
    n_tiles = 2**zoom
    tile_span = (2 * _WEB_MERCATOR_LIMIT) / n_tiles
    minx = -_WEB_MERCATOR_LIMIT + tile_x * tile_span
    maxx = minx + tile_span
    maxy = _WEB_MERCATOR_LIMIT - tile_y * tile_span
    miny = maxy - tile_span
    return minx, maxx, miny, maxy


def _choose_satellite_zoom(x_span: float, y_span: float) -> int:
    span = max(x_span, y_span)
    if span <= 1500:
        return 16
    if span <= 3000:
        return 15
    if span <= 7000:
        return 14
    if span <= 15000:
        return 13
    if span <= 30000:
        return 12
    if span <= 60000:
        return 11
    return 10


def _fetch_satellite_tile(tile_x: int, tile_y: int, zoom: int) -> np.ndarray | None:
    url = (
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/"
        f"tile/{zoom}/{tile_y}/{tile_x}"
    )
    try:
        response = httpx.get(url, timeout=20.0)
        response.raise_for_status()
        return plt.imread(BytesIO(response.content), format="jpeg")
    except Exception:
        return None


def _add_satellite_basemap(ax, *, crs: object) -> bool:
    if str(crs).upper() not in {"EPSG:3857", "3857"}:
        return False

    minx, maxx = ax.get_xlim()
    miny, maxy = ax.get_ylim()
    x_span = maxx - minx
    y_span = maxy - miny
    if x_span <= 0 or y_span <= 0:
        return False

    zoom = _choose_satellite_zoom(x_span, y_span)
    min_tile_x, max_tile_y = _mercator_to_tile(minx, miny, zoom)
    max_tile_x, min_tile_y = _mercator_to_tile(maxx, maxy, zoom)

    added_any = False
    for tile_x in range(min(min_tile_x, max_tile_x), max(min_tile_x, max_tile_x) + 1):
        for tile_y in range(min(min_tile_y, max_tile_y), max(min_tile_y, max_tile_y) + 1):
            image = _fetch_satellite_tile(tile_x, tile_y, zoom)
            if image is None:
                continue
            tile_minx, tile_maxx, tile_miny, tile_maxy = _tile_bounds(tile_x, tile_y, zoom)
            ax.imshow(
                image,
                extent=(tile_minx, tile_maxx, tile_miny, tile_maxy),
                interpolation="bilinear",
                zorder=0,
            )
            added_any = True

    return added_any


def _add_scalebar(ax, length_m: float | None = None):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    width = x1 - x0
    height = y1 - y0
    if width <= 0 or height <= 0:
        return

    if length_m is None:
        target = width * 0.2
        choices = np.array([100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000], dtype=float)
        length_m = float(choices[np.argmin(np.abs(choices - target))])

    start_x = x0 + width * 0.06
    start_y = y0 + height * 0.08
    end_x = start_x + length_m

    ax.plot([start_x, end_x], [start_y, start_y], color="#ffffff", linewidth=3, solid_capstyle="butt")
    ax.plot([start_x, start_x], [start_y - height * 0.008, start_y + height * 0.008], color="#ffffff", linewidth=2)
    ax.plot([end_x, end_x], [start_y - height * 0.008, start_y + height * 0.008], color="#ffffff", linewidth=2)

    if length_m >= 1000:
        label = f"{length_m / 1000:.0f} km"
    else:
        label = f"{int(length_m)} m"
    ax.text((start_x + end_x) / 2, start_y + height * 0.02, label, ha="center", va="bottom", fontsize=9, color="#ffffff")


def make_size_scaler(values, min_size=50, max_size=400, pad=0.1):

    values = pd.Series(values).astype(float)

    vmin = values.min()
    vmax = values.max()

    if vmax == vmin:
        return lambda x: (min_size + max_size) / 2

    # add padding so min/max do not hit exact limits
    value_range = vmax - vmin
    vmin = max(0, vmin - value_range * pad)
    vmax = vmax + value_range * pad

    sqrt_min = np.sqrt(vmin)
    sqrt_max = np.sqrt(vmax)

    def scale(x):
        return min_size + (
            (np.sqrt(x) - sqrt_min)
            / (sqrt_max - sqrt_min)
            * (max_size - min_size)
        )

    return scale


# ---------------------------------------------------------------------------
# Cartography helpers (station_map report layout)
# ---------------------------------------------------------------------------

def _nice_degree_step(span_deg: float, target_ticks: int = 5) -> float:
    if span_deg <= 0:
        return 0.1
    raw = span_deg / max(1, target_ticks)
    exp = math.floor(math.log10(raw))
    base = 10 ** exp
    scaled = raw / base
    if scaled <= 1:
        nice = 1
    elif scaled <= 2:
        nice = 2
    elif scaled <= 5:
        nice = 5
    else:
        nice = 10
    return float(nice * base)


def _format_lon(lon: float) -> str:
    hemi = "E" if lon >= 0 else "W"
    return f"{abs(lon):.2f}°{hemi}"


def _format_lat(lat: float) -> str:
    hemi = "N" if lat >= 0 else "S"
    return f"{abs(lat):.2f}°{hemi}"


def _add_lonlat_ticks(ax, *, font_family: str = "DejaVu Sans", color: str = "#111111") -> None:
    """Draw WGS84 lon/lat ticks outside a Web Mercator map frame."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    to_lonlat = Transformer.from_crs(3857, 4326, always_xy=True)
    to_merc = Transformer.from_crs(4326, 3857, always_xy=True)

    lon0, lat0 = to_lonlat.transform(x0, y0)
    lon1, lat1 = to_lonlat.transform(x1, y1)
    lon_min, lon_max = sorted([lon0, lon1])
    lat_min, lat_max = sorted([lat0, lat1])

    lon_step = _nice_degree_step(lon_max - lon_min)
    lat_step = _nice_degree_step(lat_max - lat_min)

    def _tick_start(vmin: float, step: float) -> float:
        return math.ceil(vmin / step) * step

    lon_ticks = []
    lon = _tick_start(lon_min, lon_step)
    while lon <= lon_max + 1e-9:
        lon_ticks.append(lon)
        lon += lon_step

    lat_ticks = []
    lat = _tick_start(lat_min, lat_step)
    while lat <= lat_max + 1e-9:
        lat_ticks.append(lat)
        lat += lat_step

    tick_kw = dict(color=color, linewidth=0.8, clip_on=False, zorder=6)
    label_kw = dict(fontsize=7, color=color, fontfamily=font_family, clip_on=False)

    # Outward tick length in data coords; labels sit against the tick tip.
    dy = (y1 - y0) * 0.02
    dx = (x1 - x0) * 0.02
    label_pad = 1.05

    # Bottom / top longitude ticks (pointing outside the frame).
    for lon in lon_ticks:
        x, _ = to_merc.transform(lon, (lat_min + lat_max) / 2)
        if not (x0 <= x <= x1):
            continue
        ax.plot([x, x], [y0, y0 - dy], **tick_kw)
        ax.plot([x, x], [y1, y1 + dy], **tick_kw)
        ax.text(x, y0 - dy * label_pad, _format_lon(lon), ha="center", va="top", **label_kw)
        ax.text(x, y1 + dy * label_pad, _format_lon(lon), ha="center", va="bottom", **label_kw)

    # Left / right latitude ticks (pointing outside the frame).
    for lat in lat_ticks:
        _, y = to_merc.transform((lon_min + lon_max) / 2, lat)
        if not (y0 <= y <= y1):
            continue
        ax.plot([x0, x0 - dx], [y, y], **tick_kw)
        ax.plot([x1, x1 + dx], [y, y], **tick_kw)
        ax.text(x0 - dx * label_pad, y, _format_lat(lat), ha="right", va="center", **label_kw)
        ax.text(x1 + dx * label_pad, y, _format_lat(lat), ha="left", va="center", **label_kw)


def _axes_frac_per_inch(ax) -> tuple[float, float]:
    """Axes-fraction units per inch for an axes spanning 0-1 in both directions."""
    fig_w, fig_h = ax.figure.get_size_inches()
    pos = ax.get_position()
    width_in = max(pos.width * fig_w, 1e-6)
    height_in = max(pos.height * fig_h, 1e-6)
    return 1.0 / width_in, 1.0 / height_in


def _nice_scalebar_length(target_m: float) -> float:
    """Largest 1/2/5 x 10^k value that still fits the available bar width."""
    if target_m <= 0:
        return 100.0
    exponent = math.floor(math.log10(target_m))
    for mantissa in (5.0, 2.0, 1.0):
        candidate = mantissa * 10.0**exponent
        if candidate <= target_m:
            return candidate
    return 10.0**exponent


def _draw_north_arrow(
    ax,
    *,
    x: float,
    y: float,
    height_in: float = 0.34,
    color: str = "#111111",
    background: str = "#ffffff",
) -> float:
    """Two-tone north arrow drawn in axes-fraction coordinates.

    ``x``/``y`` are the arrow centre and base; returns the y position just
    below the arrow so callers can stack further items underneath.
    """
    fx, fy = _axes_frac_per_inch(ax)
    arrow_h = height_in * fy
    arrow_w = height_in * 0.42 * fx

    tip = y + arrow_h
    waist = y + arrow_h * 0.28
    common = dict(closed=True, edgecolor=color, linewidth=0.6, zorder=4, clip_on=False)
    ax.add_patch(Polygon([(x, tip), (x - arrow_w, y), (x, waist)], facecolor=color, **common))
    ax.add_patch(Polygon([(x, tip), (x + arrow_w, y), (x, waist)], facecolor=background, **common))
    ax.text(
        x,
        tip + 0.02 * fy,
        "N",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color=color,
        zorder=4,
        clip_on=False,
    )
    return y


def _draw_scalebar(
    ax,
    map_ax,
    *,
    x: float,
    y: float,
    max_width: float = 0.78,
    color: str = "#111111",
    background: str = "#ffffff",
) -> tuple[float, float]:
    """Segmented scale bar drawn in axes-fraction coordinates of a sidebar axes.

    The bar length is derived from the Web Mercator extent of ``map_ax``,
    corrected to ground distance at the centre latitude of the map. Returns the
    drawn bar's ``(width, height)`` in axes fractions so callers can align other
    elements to it.
    """
    x0, x1 = map_ax.get_xlim()
    y0, y1 = map_ax.get_ylim()
    data_w = x1 - x0
    data_h = y1 - y0
    if data_w <= 0 or data_h <= 0:
        return 0.0, 0.0

    fig_w, fig_h = map_ax.figure.get_size_inches()
    map_pos = map_ax.get_position()
    # With aspect="equal" the drawn map is letterboxed inside its subplot box,
    # so the tighter of the two dimensions sets the projected metres per inch.
    merc_per_in = max(
        data_w / max(map_pos.width * fig_w, 1e-6),
        data_h / max(map_pos.height * fig_h, 1e-6),
    )

    _, lat_centre = Transformer.from_crs(3857, 4326, always_xy=True).transform(
        (x0 + x1) / 2, (y0 + y1) / 2
    )
    ground_per_in = merc_per_in * math.cos(math.radians(lat_centre))
    if not np.isfinite(ground_per_in) or ground_per_in <= 0:
        return 0.0, 0.0

    fx, fy = _axes_frac_per_inch(ax)
    bar_in = _nice_scalebar_length(ground_per_in * (max_width / fx)) / ground_per_in
    bar_w = bar_in * fx
    length_m = bar_in * ground_per_in
    bar_h = 0.075 * fy

    n_segs = 4
    seg_w = bar_w / n_segs
    for i in range(n_segs):
        ax.add_patch(
            Rectangle(
                (x + i * seg_w, y),
                seg_w,
                bar_h,
                facecolor=color if i % 2 == 0 else background,
                edgecolor=color,
                linewidth=0.7,
                zorder=4,
                clip_on=False,
            )
        )

    unit_km = length_m >= 1000
    for frac in (0.0, 0.5, 1.0):
        value = length_m * frac / 1000 if unit_km else length_m * frac
        label = f"{value:g}"
        if frac == 1.0:
            label += " km" if unit_km else " m"
        ax.text(
            x + bar_w * frac,
            y + bar_h * 1.5,
            label,
            ha="center",
            va="bottom",
            fontsize=7,
            color=color,
            zorder=4,
            clip_on=False,
        )
    return bar_w, bar_h


def _default_logo_path() -> Path | None:
    """Locate the bundled Okala lockup, falling back to a repo-level assets folder."""
    candidates = [Path(__file__).parent / "assets" / "okala_logo.png"]
    for parent in Path(__file__).resolve().parents[:4]:
        candidates.extend(sorted((parent / "assets").glob("*okala*ogo*.png")))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _load_okala_logo(logo_path: str | Path | None) -> np.ndarray | None:
    """Load Okala lockup as RGBA (mint logo for dark legend panels)."""
    if logo_path is None:
        logo_path = _default_logo_path()
    if logo_path is None:
        return None
    path = Path(logo_path)
    if not path.exists():
        warnings.warn(f"Okala logo not found at {path}", stacklevel=2)
        return None
    try:
        img = Image.open(path).convert("RGBA")
        return np.asarray(img)
    except Exception as exc:
        warnings.warn(f"Could not load Okala logo: {exc}", stacklevel=2)
        return None


# Maps wider than this (data span_x / span_y) put the legend under the map.
_WIDE_MAP_ASPECT = 1.55


def _station_map_legend_layout(span_x: float, span_y: float) -> str:
    """Choose ``side`` or ``bottom`` legend placement from the map data aspect."""
    if span_y <= 0:
        return "side"
    return "bottom" if (span_x / span_y) >= _WIDE_MAP_ASPECT else "side"


def _map_meta_lines(*, client: str | None = None) -> list[str]:
    lines = []
    if client:
        lines.append(f"Client: {client}")
    lines.extend(
        [
            "Projection: Web Mercator (EPSG:3857)",
            "Grid: WGS84 (EPSG:4326)",
            "Basemap: Esri World Imagery",
            "Data: Okala / NatureCube",
            f"Date: {date.today().strftime('%b %Y')}",
        ]
    )
    return lines


def _draw_station_map_sidebar(
    ax,
    *,
    types_present: list[str],
    color_map: dict[str, object],
    has_boundary: bool,
    logo_rgba: np.ndarray | None,
    title: str = "Legend",
    map_ax=None,
    panel_top: float = 1.0,
    panel_bottom: float = 0.0,
    client: str | None = None,
    show_size_legend: bool = True,
    boundary_label: str = "Project boundary",
) -> None:
    """Vertical legend panel on the Okala dark ground, aligned to the map frame.

    ``panel_top``/``panel_bottom`` are the map frame edges in this axes'
    fraction coordinates; the panel grows downwards if its content needs more
    room than the map frame height.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fx, fy = _axes_frac_per_inch(ax)

    pad = 0.20 * fy
    left = 0.08
    row_h = 0.24 * fy
    logo_w = 0.72

    logo_h = 0.0
    if logo_rgba is not None:
        img_h, img_w = logo_rgba.shape[:2]
        logo_h = (logo_w / fx) * (img_h / img_w) * fy

    meta_lines = _map_meta_lines(client=client)
    meta_h = len(meta_lines) * 0.19 * fy

    scale_h = 0.075 * fy * 1.5 + 0.14 * fy + 0.50 * fy
    size_legend_h = (0.30 * fy + row_h * 3) if show_size_legend else 0.0
    entries_h = (
        0.34 * fy
        + (row_h if has_boundary else 0.0)
        + row_h * len(types_present)
        + size_legend_h
    )
    needed = pad + logo_h + 0.28 * fy + entries_h + 0.34 * fy + scale_h + 0.40 * fy + meta_h + pad

    top = min(1.0, max(panel_top, needed))
    bottom = max(0.0, min(panel_bottom, top - needed))
    ax.add_patch(
        Rectangle(
            (0.0, bottom),
            1.0,
            top - bottom,
            facecolor=PANEL_BG,
            edgecolor="none",
            zorder=0,
            clip_on=False,
        )
    )

    def rule(y: float) -> None:
        ax.plot([left, 1 - left], [y, y], color=PANEL_TEXT, alpha=0.25, linewidth=0.8, zorder=1)

    y = top - pad

    # Mint lockup sits at the head of the panel, on the dark ground.
    if logo_rgba is not None:
        ax.imshow(
            logo_rgba,
            extent=((1 - logo_w) / 2, (1 + logo_w) / 2, y - logo_h, y),
            aspect="auto",
            zorder=2,
            interpolation="bilinear",
        )
        y -= logo_h + 0.14 * fy
        rule(y)
        y -= 0.14 * fy

    ax.text(left, y, title, fontsize=13, fontweight="bold", color=PANEL_TEXT, va="top", fontfamily="DejaVu Sans")
    y -= 0.44 * fy

    chip_w = 0.23 * fx
    label_x = left + chip_w + 0.05

    if has_boundary:
        ax.plot([left, left + chip_w], [y, y], color=PANEL_TEXT, linewidth=2.4, solid_capstyle="butt", zorder=3)
        ax.text(label_x, y, boundary_label, fontsize=9, color=PANEL_TEXT, va="center")
        y -= row_h

    for sensor in types_present:
        color = color_map.get(sensor, LOGO_MINT)
        chip_s = 62
        if len(types_present) > 1 and not show_size_legend:
            chip_s = max(
                28,
                min(
                    95,
                    SENSOR_MARKER_SIZES.get(_canonical_measurement_type(sensor), 100) * 0.45,
                ),
            )
        ax.scatter([left + chip_w / 2], [y], s=chip_s, c=[color], edgecolors="#1f2933", linewidths=0.8, zorder=3)
        ax.text(label_x, y, str(sensor), fontsize=9, color=PANEL_TEXT, va="center")
        y -= row_h

    if show_size_legend:
        # Match the plotted sensor colour when the map shows a single type
        # (e.g. pink for bioacoustics); mint otherwise for mixed maps.
        size_color = (
            color_map.get(types_present[0], LOGO_MINT)
            if len(types_present) == 1
            else LOGO_MINT
        )
        y -= 0.30 * fy
        ax.text(left, y, "Record count", fontsize=9, fontweight="bold", color=PANEL_ACCENT, va="center")
        y -= row_h
        for size, label in [(20, "Low"), (55, "Medium"), (110, "High")]:
            ax.scatter([left + chip_w / 2], [y], s=size, c=[size_color], edgecolors="#1f2933", linewidths=0.7, zorder=3)
            ax.text(label_x, y, label, fontsize=8, color=PANEL_TEXT, va="center")
            y -= row_h

    # Scale bar first, so the north arrow can be centred on the drawn bar. The
    # pair is centred in whatever space is left above the source metadata.
    meta_rule_y = bottom + pad + meta_h + 0.12 * fy
    if map_ax is not None:
        slack = (y - 0.20 * fy - meta_rule_y) - scale_h
        bar_y = meta_rule_y + max(slack / 2, 0.10 * fy)
        bar_w, bar_h = _draw_scalebar(
            ax,
            map_ax,
            x=left,
            y=bar_y,
            max_width=1 - 2 * left,
            color=PANEL_TEXT,
            background=PANEL_BG,
        )
        if bar_w > 0:
            _draw_north_arrow(
                ax,
                x=left + bar_w / 2,
                y=bar_y + bar_h * 1.5 + 0.14 * fy,
                color=PANEL_TEXT,
                background=PANEL_BG,
            )

    # Metadata pinned to the foot of the panel
    meta_y = bottom + pad
    rule(meta_rule_y)
    for line in reversed(meta_lines):
        ax.text(left, meta_y, line, fontsize=7, color=PANEL_MUTED, va="bottom")
        meta_y += 0.19 * fy


def _draw_station_map_footer(
    ax,
    *,
    types_present: list[str],
    color_map: dict[str, object],
    has_boundary: bool,
    logo_rgba: np.ndarray | None,
    title: str = "Legend",
    map_ax=None,
    panel_left: float = 0.0,
    panel_right: float = 1.0,
    client: str | None = None,
    show_size_legend: bool = True,
    boundary_label: str = "Project boundary",
) -> None:
    """Horizontal legend strip under a wide map, aligned to the map frame.

    ``panel_left``/``panel_right`` are the map frame edges in this axes'
    fraction coordinates. Content is laid out left-to-right: logo, legend,
    record-count key, scale/north, then source metadata.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fx, fy = _axes_frac_per_inch(ax)

    left = max(0.0, min(panel_left, panel_right))
    right = min(1.0, max(panel_left, panel_right))
    width = max(right - left, 0.2)
    pad_x = 0.12 * fx
    pad_y = 0.14 * fy
    top = 1.0 - pad_y
    bottom = pad_y

    ax.add_patch(
        Rectangle(
            (left, 0.0),
            width,
            1.0,
            facecolor=PANEL_BG,
            edgecolor="none",
            zorder=0,
            clip_on=False,
        )
    )

    x = left + pad_x
    chip_w = 0.18 * fx
    row_h = 0.22 * fy
    mid_y = 0.52

    # Logo on the left.
    if logo_rgba is not None:
        img_h, img_w = logo_rgba.shape[:2]
        logo_w = min(1.55 * fx, width * 0.18)
        logo_h = (logo_w / fx) * (img_h / img_w) * fy
        logo_h = min(logo_h, top - bottom - 0.04)
        logo_y0 = mid_y - logo_h / 2
        ax.imshow(
            logo_rgba,
            extent=(x, x + logo_w, logo_y0, logo_y0 + logo_h),
            aspect="auto",
            zorder=2,
            interpolation="bilinear",
        )
        x += logo_w + 0.18 * fx
        ax.plot([x, x], [bottom + 0.06, top - 0.06], color=PANEL_TEXT, alpha=0.25, linewidth=0.8, zorder=1)
        x += 0.12 * fx

    # Legend keys.
    y = top - 0.02
    ax.text(x, y, title, fontsize=12, fontweight="bold", color=PANEL_TEXT, va="top", fontfamily="DejaVu Sans")
    y -= 0.34 * fy
    label_x = x + chip_w + 0.04
    if has_boundary:
        ax.plot([x, x + chip_w], [y, y], color=PANEL_TEXT, linewidth=2.2, solid_capstyle="butt", zorder=3)
        ax.text(label_x, y, boundary_label, fontsize=8, color=PANEL_TEXT, va="center")
        y -= row_h
    for sensor in types_present:
        color = color_map.get(sensor, LOGO_MINT)
        chip_s = 52
        if len(types_present) > 1 and not show_size_legend:
            chip_s = max(
                24,
                min(
                    85,
                    SENSOR_MARKER_SIZES.get(_canonical_measurement_type(sensor), 100) * 0.4,
                ),
            )
        ax.scatter([x + chip_w / 2], [y], s=chip_s, c=[color], edgecolors="#1f2933", linewidths=0.8, zorder=3)
        ax.text(label_x, y, str(sensor), fontsize=8, color=PANEL_TEXT, va="center")
        y -= row_h
    legend_right = x + 1.55 * fx
    x = legend_right + 0.14 * fx
    ax.plot([x, x], [bottom + 0.06, top - 0.06], color=PANEL_TEXT, alpha=0.25, linewidth=0.8, zorder=1)
    x += 0.12 * fx

    # Record-count key (only when marker size encodes records).
    if show_size_legend:
        size_color = (
            color_map.get(types_present[0], LOGO_MINT)
            if len(types_present) == 1
            else LOGO_MINT
        )
        y = top - 0.02
        ax.text(x, y, "Record count", fontsize=9, fontweight="bold", color=PANEL_ACCENT, va="top")
        y -= 0.34 * fy
        label_x = x + chip_w + 0.04
        for size, label in [(18, "Low"), (48, "Medium"), (95, "High")]:
            ax.scatter([x + chip_w / 2], [y], s=size, c=[size_color], edgecolors="#1f2933", linewidths=0.7, zorder=3)
            ax.text(label_x, y, label, fontsize=8, color=PANEL_TEXT, va="center")
            y -= row_h
        x += 1.15 * fx + 0.14 * fx
        ax.plot([x, x], [bottom + 0.06, top - 0.06], color=PANEL_TEXT, alpha=0.25, linewidth=0.8, zorder=1)
        x += 0.12 * fx

    # Scale bar + north arrow.
    if map_ax is not None:
        bar_w, bar_h = _draw_scalebar(
            ax,
            map_ax,
            x=x,
            y=bottom + 0.10,
            max_width=min(2.2 * fx, right - x - 1.8 * fx),
            color=PANEL_TEXT,
            background=PANEL_BG,
        )
        if bar_w > 0:
            _draw_north_arrow(
                ax,
                x=x + bar_w / 2,
                y=bottom + 0.10 + bar_h * 1.5 + 0.10 * fy,
                color=PANEL_TEXT,
                background=PANEL_BG,
            )
            x += max(bar_w, 1.4 * fx) + 0.18 * fx
        else:
            x += 1.6 * fx
    else:
        x += 1.6 * fx

    # Metadata on the far right of the strip.
    meta_lines = _map_meta_lines(client=client)
    meta_x = min(x, right - pad_x - 2.0 * fx)
    meta_y = top - 0.02
    for line in meta_lines:
        ax.text(meta_x, meta_y, line, fontsize=7, color=PANEL_MUTED, va="top")
        meta_y -= 0.18 * fy


def load_project_boundary(
    project_boundary: str | Path | gpd.GeoDataFrame | None,
    *,
    target_crs: object,
) -> gpd.GeoDataFrame | None:
    """Load a project boundary from a file or GeoDataFrame and reproject it.

    Parameters
    ----------
    project_boundary:
        Path to a vector file, a GeoDataFrame (e.g. from
        :func:`~naturecubepy.api.get_project_boundary`), or ``None``.
    target_crs:
        CRS to reproject the boundary into.

    Returns
    -------
    geopandas.GeoDataFrame or None
        The reprojected boundary, or ``None`` (with a warning) when it is
        missing, empty, unreadable, or cannot be reprojected. A boundary
        without a CRS is assumed to be EPSG:4326.
    """
    if project_boundary is None:
        return None

    try:
        if isinstance(project_boundary, gpd.GeoDataFrame):
            boundary = project_boundary.copy()
        else:
            boundary = gpd.read_file(str(project_boundary))
    except Exception as exc:
        warnings.warn(f"Could not read project boundary; no boundary will be drawn. Original error: {exc}", stacklevel=2)
        return None

    if boundary.empty:
        warnings.warn("Provided project boundary is empty; no boundary will be drawn.", stacklevel=2)
        return None

    if boundary.crs is None:
        boundary = boundary.set_crs("EPSG:4326", allow_override=True)

    try:
        return boundary.to_crs(target_crs)
    except Exception as exc:
        warnings.warn(f"Could not reproject project boundary; no boundary will be drawn. Original error: {exc}", stacklevel=2)
        return None


def load_stations(
    stations: pd.DataFrame | gpd.GeoDataFrame,
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Normalise station coordinates into ``lat`` / ``lon`` columns (EPSG:4326).

    Coordinates are taken from, in order: a GeoDataFrame ``geometry`` column
    (reprojected to EPSG:4326 if projected), latitude/longitude columns
    (``lat``/``latitude``/``Latitude`` and ``lon``/``lng``/``longitude``/``Longitude``),
    or a ``geometry`` column of shapely points or WKT strings.

    Parameters
    ----------
    stations:
        Station table, e.g. from :func:`~naturecubepy.api.get_station_info`.

    Returns
    -------
    pandas.DataFrame or geopandas.GeoDataFrame
        A copy of ``stations`` with ``lat`` and ``lon`` columns added and rows
        without valid coordinates dropped.

    Raises
    ------
    ValueError
        If no coordinate columns are present or no valid coordinates remain.
    """
    df = stations.copy()

    if isinstance(df, gpd.GeoDataFrame) and "geometry" in df.columns:
        if df.crs and not df.crs.is_geographic:
            points = df.to_crs(epsg=4326).geometry
        else:
            points = df.geometry

        df["lat"] = points.y
        df["lon"] = points.x

    else:
        lat_col = next(
            (c for c in ["lat", "latitude", "Latitude"] if c in df.columns),
            None,
        )
        lon_col = next(
            (c for c in ["lon", "lng", "longitude", "Longitude"] if c in df.columns),
            None,
        )

        if lat_col is not None and lon_col is not None:
            df["lat"] = df[lat_col]
            df["lon"] = df[lon_col]
        elif "geometry" in df.columns:
            geoms = []
            for value in df["geometry"]:
                if value is None or (isinstance(value, float) and pd.isna(value)):
                    geoms.append(None)
                    continue
                if hasattr(value, "x") and hasattr(value, "y"):
                    geoms.append(value)
                    continue
                try:
                    geoms.append(shapely_wkt.loads(str(value)))
                except Exception:
                    geoms.append(None)
            gdf = gpd.GeoDataFrame(df, geometry=geoms, crs="EPSG:4326")
            gdf = gdf[gdf.geometry.notna()].copy()
            df = gdf
            df["lat"] = df.geometry.y
            df["lon"] = df.geometry.x
        else:
            raise ValueError(
                "Input must contain either a geometry column or latitude/longitude columns"
            )

    df = df.dropna(subset=["lat", "lon"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid station coordinates found")

    return df


def station_map(
    stations: pd.DataFrame | gpd.GeoDataFrame,
    measurement_type: str = "all",
    *,
    project_boundary: str | Path | gpd.GeoDataFrame | None = None,
    output_path: str | Path | None = None,
    logo_path: str | Path | None = None,
    client: str | None = None,
    size_by_records: bool = True,
    marker_size: float = 100.0,
    boundary_label: str = "Project boundary",
    fit_extent_to_boundary: bool = True,
    color_overrides: dict[str, object] | None = None,
):
    """Cartography-style sampling map for reports.

    Layout matches Okala map products: satellite map with lon/lat edge
    coordinates (no axis titles) and a legend panel on the Okala dark ground
    carrying the mint lockup, sensor keys, north arrow, segmented scale bar,
    and source metadata. ``client`` is shown in the legend when provided.

    Wide maps (data aspect ≥ ``_WIDE_MAP_ASPECT``) place the legend under the
    map; otherwise the legend sits in a right-hand sidebar.

    ``logo_path`` defaults to the mint Okala lockup bundled with the package;
    pass a path to override it.

    When ``size_by_records`` is False (used for the combined all-locations
    map), marker size is fixed per sensor type via ``SENSOR_MARKER_SIZES``
    so colocated sensors read as nested circles; the record-count size key
    is omitted from the legend. A single-type map uses ``marker_size``.
    """
    def _no_stations_figure():
        fig, ax = plt.subplots(figsize=(10, 7), facecolor=PANEL_BG)
        ax.set_facecolor(PANEL_BG)
        ax.text(
            0.5,
            0.5,
            "No sampling locations available for selected sensor",
            ha="center",
            va="center",
            color=PANEL_TEXT,
            transform=ax.transAxes,
        )
        ax.axis("off")
        return fig

    try:
        gdf = load_stations(stations)
    except ValueError:
        return _no_stations_figure()

    if measurement_type != "all":
        if "measurement_type" not in gdf.columns:
            raise ValueError("No measurement_type column available")
        gdf = gdf[gdf["measurement_type"] == measurement_type].copy()

    if gdf.empty:
        return _no_stations_figure()

    if not isinstance(gdf, gpd.GeoDataFrame):
        gdf = gpd.GeoDataFrame(
            gdf,
            geometry=gpd.points_from_xy(gdf["lon"], gdf["lat"]),
            crs="EPSG:4326",
        )
    elif gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)

    gdf_plot = gdf.to_crs(epsg=3857)
    if "record_count" not in gdf_plot.columns:
        gdf_plot["record_count"] = 1
    gdf_plot["record_count"] = pd.to_numeric(gdf_plot["record_count"], errors="coerce").fillna(1)

    if size_by_records:
        scale_size = make_size_scaler(gdf_plot["record_count"])
        gdf_plot["plot_size"] = gdf_plot["record_count"].apply(scale_size)
    elif "measurement_type" in gdf_plot.columns and gdf_plot["measurement_type"].nunique(dropna=True) > 1:
        gdf_plot["plot_size"] = gdf_plot["measurement_type"].map(
            lambda t: float(
                SENSOR_MARKER_SIZES.get(_canonical_measurement_type(t), marker_size)
            )
        )
    else:
        gdf_plot["plot_size"] = float(marker_size)

    types = sorted(gdf_plot["measurement_type"].fillna("Unknown").unique().tolist()) if "measurement_type" in gdf_plot.columns else ["Station"]
    # Use the light Okala brand tints so sensor types remain distinct while
    # retaining enough contrast over satellite imagery.
    overrides = {str(k): v for k, v in (color_overrides or {}).items()}
    color_map = {
        t: overrides.get(
            str(t),
            SENSOR_COLORS.get(_canonical_measurement_type(t), LOGO_MINT),
        )
        for t in types
    }

    boundary_gdf = load_project_boundary(project_boundary, target_crs=gdf_plot.crs)
    if boundary_gdf is not None:
        boundary_gdf = boundary_gdf[boundary_gdf.geometry.notna()].copy()
        if boundary_gdf.empty:
            boundary_gdf = None

    minx, miny, maxx, maxy = gdf_plot.total_bounds
    if boundary_gdf is not None and fit_extent_to_boundary:
        bminx, bminy, bmaxx, bmaxy = boundary_gdf.total_bounds
        if np.isfinite([bminx, bminy, bmaxx, bmaxy]).all():
            minx = min(minx, bminx)
            miny = min(miny, bminy)
            maxx = max(maxx, bmaxx)
            maxy = max(maxy, bmaxy)

    span_x = max(maxx - minx, 1.0)
    span_y = max(maxy - miny, 1.0)
    pad_x = span_x * 0.08
    pad_y = span_y * 0.08
    # Padded extent drives both the axes limits and the figure aspect so
    # equal-aspect drawing fills the map slot instead of letterboxing a gap.
    view_w = span_x + 2 * pad_x
    view_h = span_y + 2 * pad_y
    layout = _station_map_legend_layout(span_x, span_y)

    if layout == "bottom":
        fig_w = 12.0
        margin_l, margin_r = 0.07, 0.07
        map_w_in = fig_w * (1.0 - margin_l - margin_r)
        map_h_in = map_w_in * (view_h / view_w)
        footer_in = 1.30
        # Space for bottom lon labels between the map frame and the footer.
        label_gap_in = 0.28
        top_in = 0.32
        bot_in = 0.0
        fig_h = float(np.clip(top_in + map_h_in + label_gap_in + footer_in + bot_in, 4.5, 12.0))
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor=PANEL_BG)
        ax = fig.add_axes(
            [margin_l, (bot_in + footer_in + label_gap_in) / fig_h, 1.0 - margin_l - margin_r, map_h_in / fig_h]
        )
        # Full-bleed footer strip: edge to edge of the figure.
        ax_leg = fig.add_axes(
            [0.0, bot_in / fig_h, 1.0, footer_in / fig_h]
        )
    else:
        fig = plt.figure(figsize=(11.5, 8.0), facecolor=PANEL_BG)
        # wspace leaves room for the map's right-hand latitude labels, which are
        # drawn outside the map frame and would otherwise run into the legend.
        gs = GridSpec(
            1,
            2,
            width_ratios=[3.05, 1.0],
            wspace=0.12,
            left=0.06,
            right=0.98,
            top=0.94,
            bottom=0.08,
        )
        ax = fig.add_subplot(gs[0, 0])
        ax_leg = fig.add_subplot(gs[0, 1])

    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)

    if not _add_satellite_basemap(ax, crs=gdf_plot.crs):
        warnings.warn("Could not load satellite basemap; plotting without tiles.", stacklevel=2)

    if boundary_gdf is not None:
        # Clip admin overlays to the map view so nation-scale layers do not
        # dominate; project boundaries keep the thicker white outline.
        if not fit_extent_to_boundary:
            from shapely.geometry import box

            view = box(minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y)
            boundary_gdf = boundary_gdf[boundary_gdf.intersects(view)].copy()
        admin_style = "department" in str(boundary_label).casefold()
        if admin_style:
            boundary_gdf.boundary.plot(ax=ax, color="#111111", linewidth=2.2, alpha=0.55, zorder=3)
            boundary_gdf.boundary.plot(ax=ax, color="#F8F5E4", linewidth=1.1, alpha=0.95, zorder=4)
        else:
            # Dark halo under a thick white line so the boundary reads over both
            # bright and dark satellite imagery.
            boundary_gdf.boundary.plot(ax=ax, color="#111111", linewidth=5.0, alpha=0.45, zorder=3)
            boundary_gdf.boundary.plot(ax=ax, color="#ffffff", linewidth=2.8, zorder=4)

    group_col = gdf_plot["measurement_type"].fillna("Unknown") if "measurement_type" in gdf_plot.columns else pd.Series(["Station"] * len(gdf_plot), index=gdf_plot.index)
    sensor_groups = list(gdf_plot.groupby(group_col, sort=False))
    # Larger markers first so smaller sensor types remain visible when colocated.
    sensor_groups.sort(
        key=lambda item: -float(item[1]["plot_size"].iloc[0]) if len(item[1]) else 0.0
    )
    for z, (sensor, group) in enumerate(sensor_groups):
        ax.scatter(
            group.geometry.x,
            group.geometry.y,
            s=group["plot_size"],
            c=[color_map.get(sensor, "#999999")],
            edgecolors="#1f2933",
            linewidths=0.8,
            alpha=0.9,
            zorder=5 + z,
            label=str(sensor),
        )

    # Lon/lat edge coordinates only — no axis titles (e.g. Longitude/Latitude).
    _add_lonlat_ticks(ax, color=PANEL_TEXT)
    ax.set_xlabel("")
    ax.set_ylabel("")

    ax.set_aspect("equal")
    ax.set_facecolor(PANEL_BG)
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(PANEL_TEXT)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    ax.set_xticks([])
    ax.set_yticks([])

    # Equal aspect can still nudge the map frame; resolve positions after a
    # draw so the legend panel lines up with the drawn map edges.
    fig.canvas.draw()
    map_pos = ax.get_position()
    leg_pos = ax_leg.get_position()

    if layout == "bottom":
        # Keep the footer full-bleed left/right; only nudge its vertical band
        # up under the drawn map frame (room for lon labels).
        fig_h = fig.get_size_inches()[1]
        label_gap = 0.28 / fig_h
        footer_h = min(leg_pos.height, 1.30 / fig_h)
        new_y1 = map_pos.y0 - label_gap
        new_y0 = max(0.0, new_y1 - footer_h)
        ax_leg.set_position([0.0, new_y0, 1.0, new_y1 - new_y0])
        leg_pos = ax_leg.get_position()
        # Content insets align with the map frame inside the full-width bar.
        content_left = map_pos.x0 / max(leg_pos.width, 1e-6)
        content_right = map_pos.x1 / max(leg_pos.width, 1e-6)
    else:
        content_left = 0.0
        content_right = 1.0

    logo_rgba = _load_okala_logo(logo_path)
    legend_kwargs = dict(
        types_present=types,
        color_map=color_map,
        has_boundary=boundary_gdf is not None,
        logo_rgba=logo_rgba,
        title="Legend",
        map_ax=ax,
        client=client,
        show_size_legend=size_by_records,
        boundary_label=boundary_label,
    )
    if layout == "bottom":
        _draw_station_map_footer(
            ax_leg,
            panel_left=content_left,
            panel_right=content_right,
            **legend_kwargs,
        )
    else:
        _draw_station_map_sidebar(
            ax_leg,
            panel_top=(map_pos.y1 - leg_pos.y0) / leg_pos.height,
            panel_bottom=(map_pos.y0 - leg_pos.y0) / leg_pos.height,
            **legend_kwargs,
        )

    if output_path is not None:
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.05,
            facecolor=fig.get_facecolor(),
            edgecolor="none",
        )

    return fig


# ---------------------------------------------------------------------------
# Mapping Functions (explorers / timelines)
# ---------------------------------------------------------------------------
def station_explorer(
    stations: pd.DataFrame | gpd.GeoDataFrame,
    measurement_type: str | None = "all",
) -> folium.Map:
    """Plot station locations on an interactive Folium map.

    Circle markers are sized proportionally to the number of media records
    at each station.

    Parameters
    ----------
    stations:
        A DataFrame or GeoDataFrame containing station information.
    measurement_type:
        One of 'all' (default), 'Camera'

    Returns
    -------
    folium.Map
        An interactive map widget.

    Examples
    --------
    >>> m = station_explorer(stations)  # doctest: +SKIP
    """
    df = load_stations(stations)

    # ---- Sensor filtering ----
    if measurement_type != "all":
        if "measurement_type" not in df.columns:
            raise ValueError("No measurement_type column available")

        df = df[df["measurement_type"] == measurement_type].copy()

    # ---- Map centre ----
    m = folium.Map(
        location=[df["lat"].mean(), df["lon"].mean()],
        zoom_start=10,
        tiles="Esri WorldImagery",
    )

    # ---- Marker scaling ----
    counts = df.get("record_count", pd.Series(1, index=df.index)).fillna(1)

    min_count = counts.min()
    max_count = counts.max()
    count_range = max_count - min_count

    def rescale(value, low=5, high=15):
        if count_range == 0:
            return (low + high) / 2

        return low + (value - min_count) / count_range * (high - low)

    # ---- Add markers ----
    for _, row in df.iterrows():

        record_count = row.get("record_count", 1)

        popup_html = f"""
        Device ID: {row.get('device_id', '')}<br>
        Measurement type: {row.get('measurement_type', '')}<br>
        Data type: {row.get('data_type', '')}<br>
        Start time: {row.get('project_system_record_start_timestamp', '')}<br>
        End time: {row.get('project_system_record_end_timestamp', '')}<br>
        No. media files: {record_count}<br>
        """

        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=rescale(record_count),
            tooltip=str(row.get("device_id", "")),
            popup=folium.Popup(popup_html, max_width=300),
            color="red",
            fill=True,
            fill_opacity=0.6,
            opacity=0.2,
        ).add_to(m)

    return m


def camera_activity_timeline(
    df: pd.DataFrame,
    *,
    id_col: str | None = None,
    start_cols: list[str] | None = None,
    end_cols: list[str] | None = None,
    figsize=(8.5, 5),
    save_path: str | Path | None = None,
    font_family="Arial",
    marker_size=24,
    day_lines=True,
    font_size=11
):
    """
    Plot camera deployment activity timeline.

    Classic Gantt layout: one horizontal bar per sampling location on a
    continuous calendar axis. Prefer location / deployment identifiers over
    ``device_id`` so reused hardware does not collapse into a single bar
    spanning every site it visited. The x-axis runs from the earliest
    deployment start (left) to the latest deployment end (right). Shaded year
    bands and year labels are always drawn (including single-year spans); New
    Year dividers appear when the window crosses a year boundary.

    Parameters
    ----------
    df:
        Camera deployment dataframe.

    id_col:
        Location / deployment identifier column. When omitted, prefers
        ``feature_name`` / ``parcel_id`` / ``Parcel_id``, then ``feature_id``,
        ``project_system_record_id``, ``station_name``, and only falls back to
        ``device_id``. Each input row remains its own timeline bar (redeployments
        at the same parcel are not merged into one min–max window).

    start_cols:
        Candidate start timestamp columns.

    end_cols:
        Candidate end timestamp columns.

    marker_size:
        Marker area for the start/end points.

    day_lines:
        Draw a faint vertical line on every day covered by a deployment when
        the plotted span is short enough to stay readable.

    Returns
    -------
    fig, timeline_df
    """

    start_cols = start_cols or [
        "installation_timestamp",
        "deployment_timestamp",
        "project_system_record_start_timestamp",
    ]

    end_cols = end_cols or [
        "removal_timestamp",
        "project_system_record_end_timestamp",
    ]

    if df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(
            0.5,
            0.5,
            "No camera records available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.axis("off")
        return fig, pd.DataFrame()

    work = df.copy()

    id_col = id_col or next(
        (
            c for c in [
                "feature_name",
                "parcel_id",
                "Parcel_id",
                "feature_id",
                "project_system_record_id",
                "station_name",
                "device_id",
            ]
            if c in work.columns
        ),
        None,
    )

    if id_col is None:
        raise KeyError("No camera identifier column found")

    start_cols = [c for c in start_cols if c in work.columns]
    end_cols = [c for c in end_cols if c in work.columns]

    if not start_cols or not end_cols:
        raise KeyError("Missing timestamp columns")

    def coalesce_dates(cols):
        out = pd.Series(pd.NaT, index=work.index)
        for col in cols:
            out = out.fillna(
                pd.to_datetime(work[col], errors="coerce", utc=True)
                .dt.tz_localize(None)
            )
        return out

    work["start"] = coalesce_dates(start_cols)
    work["end"] = coalesce_dates(end_cols)

    work = work.dropna(subset=[id_col])
    work["start"] = work["start"].fillna(work["end"])
    work["end"] = work["end"].fillna(work["start"])
    work = work.dropna(subset=["start", "end"])

    work[["start", "end"]] = pd.DataFrame(
        {
            "start": work[["start", "end"]].min(axis=1),
            "end": work[["start", "end"]].max(axis=1),
        },
        index=work.index,
    )

    # One bar per deployment row. Do not min/max-aggregate by location id —
    # that would glue sequential redeployments at the same parcel into one bar.
    dedupe_cols = [id_col, "start", "end"]
    if "project_system_record_id" in work.columns:
        dedupe_cols = ["project_system_record_id"]
    timeline = (
        work.loc[:, [c for c in [id_col, "start", "end", "project_system_record_id"] if c in work.columns]]
        .drop_duplicates(subset=dedupe_cols, keep="first")
        .sort_values(["start", "end", id_col])
        .loc[:, [id_col, "start", "end"]]
        .reset_index(drop=True)
    )

    if timeline.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(
            0.5,
            0.5,
            "No camera records available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.axis("off")
        return fig, timeline

    n = len(timeline)
    y = np.arange(n, dtype=float)

    # Exact deployment window: earliest start on the left, latest end on the right.
    xlim_left = pd.Timestamp(timeline["start"].min())
    xlim_right = pd.Timestamp(timeline["end"].max())
    if xlim_right <= xlim_left:
        xlim_right = xlim_left + pd.Timedelta(hours=1)
    span_days = max((xlim_right - xlim_left).total_seconds() / 86400.0, 1.0)

    fig_height = float(np.clip(n * 0.11 + 1.15, 2.4, 16.0))
    fig, ax = plt.subplots(
        figsize=(figsize[0], fig_height),
        facecolor="white",
    )

    years = list(range(xlim_left.year, xlim_right.year + 1))
    band_cycle = [
        CORE_PALETTE[2],  # cream
        CORE_PALETTE[1],  # pale mint
        CORE_PALETTE[4],  # mint
    ]

    # Soft vertical year bands for every year present (including a single year),
    # plus New Year dividers when the span crosses a year boundary.
    for i, year in enumerate(years):
        left = max(pd.Timestamp(year=year, month=1, day=1), xlim_left)
        right = min(pd.Timestamp(year=year + 1, month=1, day=1), xlim_right)
        if right <= left:
            continue
        ax.axvspan(
            left,
            right,
            color=band_cycle[i % len(band_cycle)],
            zorder=0,
        )
    for year in years[1:]:
        boundary = pd.Timestamp(year=year, month=1, day=1)
        if xlim_left < boundary < xlim_right:
            ax.axvline(
                boundary,
                color=CORE_PALETTE[0],
                linewidth=1.1,
                linestyle="-",
                zorder=1,
            )

    if day_lines and span_days <= 120:
        tracked_days = sorted({
            day
            for start, end in zip(timeline["start"], timeline["end"])
            for day in pd.date_range(start.normalize(), end.normalize(), freq="D")
        })
        for day in tracked_days:
            ax.axvline(
                day,
                color="white",
                linewidth=0.35,
                zorder=1,
            )

    starts = mdates.date2num(timeline["start"])
    ends = mdates.date2num(timeline["end"])
    # Keep bar length equal to the real span so end markers sit on the bar tip.
    # Only same-instant deployments get a tiny nub (1 hour), never a full day.
    widths = np.maximum(ends - starts, 1.0 / 24.0)

    ax.barh(
        y,
        widths,
        left=starts,
        height=0.42,
        color=CORE_PALETTE[0],
        edgecolor="white",
        linewidth=0.7,
        zorder=2,
    )

    ax.scatter(
        starts,
        y,
        s=marker_size,
        color="#76EEC6",
        edgecolor="#093939",
        linewidth=1.0,
        zorder=3,
        clip_on=False,
    )
    ax.scatter(
        ends,
        y,
        s=marker_size,
        color="#DDA0DD",
        edgecolor="#093939",
        linewidth=1.0,
        zorder=3,
        clip_on=False,
    )

    ax.set_ylim(y.min() - 0.5, y.max() + 0.5)
    ax.set_xlim(xlim_left, xlim_right)

    # Tick strategy: years as the main landmarks on long spans; months/days when short.
    if span_days <= 45:
        ax.xaxis.set_major_locator(
            mdates.DayLocator(interval=max(1, int(span_days) // 8 or 1))
        )
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_minor_locator(mdates.DayLocator())
        xlabel = "Date"
        tick_rotation = 45
        tick_ha = "right"
    elif span_days <= 400:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator())
        xlabel = "Date"
        tick_rotation = 45
        tick_ha = "right"
    else:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator())
        xlabel = "Year"
        tick_rotation = 0
        tick_ha = "center"

    # Pin the axis ends to the real deployment bounds even if a locator
    # would otherwise favour round year/month ticks outside the window.
    ax.set_xlim(xlim_left, xlim_right)

    # Bold year labels on a twin top axis for every year in view (including a
    # single-year span). Long spans already use YearLocator on the bottom axis.
    if span_days <= 400:
        year_mids = []
        year_labels = []
        for year in years:
            left = max(pd.Timestamp(year=year, month=1, day=1), xlim_left)
            right = min(pd.Timestamp(year=year + 1, month=1, day=1), xlim_right)
            if right <= left:
                continue
            year_mids.append(left + (right - left) / 2)
            year_labels.append(str(year))
        ax_top = ax.twiny()
        ax_top.set_xlim(xlim_left, xlim_right)
        ax_top.set_xticks(year_mids)
        ax_top.set_xticklabels(year_labels)
        ax_top.tick_params(axis="x", length=0, pad=2)
        for tick in ax_top.get_xticklabels():
            tick.set_fontsize(font_size + 1)
            tick.set_fontfamily(font_family)
            tick.set_fontweight("bold")
            tick.set_color(CORE_PALETTE[0])
        for side in ("top", "right", "left"):
            ax_top.spines[side].set_visible(False)
        ax_top.spines["bottom"].set_visible(False)

    ax.set_yticks([])
    ax.set_xlabel(xlabel, fontsize=font_size, fontfamily=font_family)

    for tick in ax.get_xticklabels():
        tick.set_rotation(tick_rotation)
        tick.set_ha(tick_ha)
        tick.set_fontsize(font_size)
        tick.set_fontfamily(font_family)

    ax.grid(
        axis="x",
        which="major",
        linestyle="--",
        color=CORE_PALETTE[3],
        linewidth=0.7,
    )
    if span_days > 400:
        ax.grid(
            axis="x",
            which="minor",
            linestyle=":",
            color=CORE_PALETTE[3],
            linewidth=0.4,
            alpha=0.5,
        )
    ax.grid(False, axis="y")
    ax.set_axisbelow(True)

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

    return fig, timeline


# ---------------------------------------------------------------------------
# Species Records
# ---------------------------------------------------------------------------
def _class_record_species_counts(
    df: pd.DataFrame,
    *,
    species_detections_only: bool = False,
) -> pd.DataFrame:
    work = pd.DataFrame({
        "class": _taxonomic_class_series(df),
        "species": _species_series(df),
    })

    if species_detections_only:
        # Species-level detections only: drop blank taxa and Unknown class.
        class_key = work["class"].astype(str).str.strip().str.lower()
        work = work.loc[
            work["species"].ne("")
            & ~class_key.isin({"", "unknown", "nan", "none", "null"})
        ].copy()

    records = (
        work.groupby("class")
        .size()
        .rename("number_of_records")
    )

    species = (
        work.loc[work["species"].ne(""), ["class", "species"]]
        .drop_duplicates()
        .groupby("class")
        .size()
        .rename("number_of_species")
    )

    return (
        pd.concat([records, species], axis=1)
        .fillna(0)
        .astype(int)
        .reset_index()
        .sort_values("number_of_records", ascending=False)
        .reset_index(drop=True)
    )


def records_per_class(
    df: pd.DataFrame,
    *,
    class_levels: list[str],
    class_colors: dict[str, object] = CLASS_COLORS,
    panel: str = "both",
    font_family: str = "Arial",
    figsize: tuple[float, float] = (10.0, 3.8),
    x_label_rotation: float = 45.0,
    dpi: float = 200.0,
):
    """
    Plot records and/or species counts per taxonomic class.

    Parameters
    ----------
    panel:
        "both"    : records + species panels
        "records" : only number of records
        "species" : only number of species
    dpi:
        Figure resolution. Above the matplotlib default so labels stay sharp
        when the figure is shown inline or saved as a raster.
    """

    if panel not in {"both", "records", "species"}:
        raise ValueError(
            "panel must be 'both', 'records', or 'species'"
        )

    metrics = (
        _class_record_species_counts(df)
        .set_index("class")
        .reindex(class_levels, fill_value=0)
        .reset_index()
    )

    metrics = (
        metrics
        .query(
            "number_of_records > 0 or number_of_species > 0"
        )
        .reset_index(drop=True)
    )

    if metrics.empty:
        fig, ax = plt.subplots(
            figsize=figsize,
            dpi=dpi,
            facecolor="white",
        )

        ax.text(
            0.5,
            0.5,
            "No class data available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

        ax.set_xticks([])
        ax.set_yticks([])

        for side in ["top", "right", "left", "bottom"]:
            ax.spines[side].set_visible(False)

        return fig


    panels = {
        "records": (
            "number_of_records",
            "Number of records",
            "A",
        ),
        "species": (
            "number_of_species",
            "Number of species",
            "B",
        ),
    }


    selected = (
        list(panels)
        if panel == "both"
        else [panel]
    )

    fig, axes = plt.subplots(
        ncols=len(selected),
        figsize=figsize,
        dpi=dpi,
        squeeze=False,
        facecolor="white",
    )

    axes = axes.flatten()

    colors = [
        class_colors.get(c, "#999999")
        for c in metrics["class"]
    ]


    for ax, key in zip(axes, selected):

        column, ylabel, letter = panels[key]

        ax.bar(
            metrics["class"],
            metrics[column],
            color=colors,
            edgecolor="#333333",
            linewidth=0.6,
            clip_on=False,
        )

        _style_class_axis(
            ax,
            values=metrics[column].to_numpy(dtype=float),
            y_label=ylabel,
            panel_letter=letter,
            font_family=font_family,
            x_label_rotation=x_label_rotation,
        )


    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.22,
        top=0.94,
        wspace=0.32,
    )

    return fig


def records_species_by_monitoring_type(
    observations_by_method: dict[str, pd.DataFrame],
    *,
    class_colors: dict[str, object] = CLASS_COLORS,
    font_family: str = "Arial",
    figsize: tuple[float, float] = (10.0, 3.8),
    x_label_rotation: float = 20.0,
    dpi: float = 200.0,
):
    """Stacked bar charts of records/species by monitoring type and class.

    Panel A: number of species-level detection records per monitoring type,
    stacked by taxonomic class (Unknown / unnamed detections excluded).
    Panel B: number of named species per monitoring type, stacked by class.
    """
    method_keys = [
        key
        for key in _METHOD_PLOT_ORDER
        if key in observations_by_method
        and observations_by_method[key] is not None
        and not observations_by_method[key].empty
    ]
    # Preserve any unexpected method keys after the standard order.
    for key, frame in observations_by_method.items():
        if key in method_keys:
            continue
        if frame is None or frame.empty:
            continue
        method_keys.append(key)

    if not method_keys:
        return _empty_figure("No monitoring data available", figsize=figsize)

    per_method: dict[str, pd.DataFrame] = {}
    all_classes: set[str] = set()
    for key in method_keys:
        counts = _class_record_species_counts(
            observations_by_method[key],
            species_detections_only=True,
        )
        if counts.empty:
            continue
        per_method[key] = counts.set_index("class")
        all_classes.update(per_method[key].index.astype(str).tolist())

    if not per_method:
        return _empty_figure("No class data available", figsize=figsize)

    def _class_rank(name: str) -> tuple[int, str]:
        lower = str(name).strip().lower()
        if any(token in lower for token in ["mammalia", "mammal"]):
            return (0, lower)
        if any(token in lower for token in ["aves", "bird", "avian"]):
            return (1, lower)
        if "amphibia" in lower or "amphibian" in lower:
            return (2, lower)
        if "reptilia" in lower or "reptile" in lower:
            return (3, lower)
        if "actinopterygii" in lower or "fish" in lower:
            return (4, lower)
        if lower in {"", "unknown"}:
            return (99, lower)
        return (50, lower)

    class_levels = sorted(all_classes, key=_class_rank)
    method_labels = [
        _METHOD_PLOT_LABELS.get(key, key.replace("_", " ").title()) for key in per_method
    ]
    x = np.arange(len(method_labels))

    panels = (
        ("number_of_records", "Number of records", "A"),
        ("number_of_species", "Number of species", "B"),
    )

    fig, axes = plt.subplots(
        ncols=2,
        figsize=figsize,
        dpi=dpi,
        squeeze=False,
        facecolor="white",
    )
    axes = axes.flatten()

    legend_handles = []
    legend_labels = []
    for ax, (column, ylabel, letter) in zip(axes, panels):
        bottoms = np.zeros(len(method_labels), dtype=float)
        totals = np.zeros(len(method_labels), dtype=float)
        for class_name in class_levels:
            heights = np.array(
                [
                    float(per_method[key][column].get(class_name, 0))
                    if class_name in per_method[key].index
                    else 0.0
                    for key in per_method
                ],
                dtype=float,
            )
            if not np.any(heights > 0):
                continue
            color = class_colors.get(class_name, "#999999")
            bars = ax.bar(
                x,
                heights,
                bottom=bottoms,
                color=color,
                edgecolor="#333333",
                linewidth=0.6,
                clip_on=False,
                label=class_name,
            )
            bottoms = bottoms + heights
            totals = totals + heights
            if class_name not in legend_labels:
                legend_handles.append(bars[0])
                legend_labels.append(class_name)

        ax.set_xticks(x)
        ax.set_xticklabels(method_labels)
        _style_class_axis(
            ax,
            values=totals,
            y_label=ylabel,
            panel_letter=letter,
            font_family=font_family,
            x_label_rotation=x_label_rotation,
        )
        for lbl in ax.get_xticklabels():
            lbl.set_ha("center")
            lbl.set_rotation(0)

    if legend_handles:
        axes[1].legend(
            legend_handles,
            legend_labels,
            title="Class",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            fontsize=8,
            title_fontsize=9,
        )

    fig.subplots_adjust(
        left=0.08,
        right=0.86,
        bottom=0.16,
        top=0.94,
        wspace=0.32,
    )
    return fig


def top_species_by_class(
    df: pd.DataFrame,
    class_name: str,
    *,
    class_col="class",
    species_col="species",
    top_n=10,
):
    if df.empty:
        return pd.DataFrame(columns=["species", "records"])

    subset = df.copy()

    if class_col not in subset.columns:
        # Fall back to any taxonomic class column if present.
        for candidate in ["class", "class_", "taxonomic_class", "class_name", "taxon_class"]:
            if candidate in subset.columns:
                class_col = candidate
                break
        else:
            return pd.DataFrame(columns=["species", "records"])

    if species_col not in subset.columns:
        for candidate in ["species", "common_name", "label"]:
            if candidate in subset.columns:
                species_col = candidate
                break
        else:
            return pd.DataFrame(columns=["species", "records"])

    subset[class_col] = (
        subset[class_col]
        .astype(str)
        .str.strip()
    )

    species = (
        subset.loc[
            subset[class_col] == class_name,
            species_col,
        ]
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
    )

    return (
        species.value_counts()
        .head(top_n)
        .sort_values()
        .rename_axis("species")
        .reset_index(name="records")
    )


def plot_top_species(
    df: pd.DataFrame,
    *,
    classes: dict[str, str] = CLASS_COLORS,
    top_n: int = 10,
    figsize=(7, 6),
    x_label_rotation: float = 0,
    font_family: str = "Arial",
    panel_letters: bool = True,
):
    """
    Plot top species for supplied classes.

    Parameters
    ----------
    classes:
        Mapping of class name -> color

        Example:
        {
            "Mammalia": "blue",
            "Aves": "green",
        }
    panel_letters:
        Label each class panel with a bold letter (A, B, C, ...).
    """

    panels = []

    for class_name, color in classes.items():
        data = top_species_by_class(
            df,
            class_name,
            top_n=top_n,
        )

        if not data.empty:
            panels.append(
                (
                    class_name,
                    data,
                    color,
                )
            )


    if not panels:
        fig, ax = plt.subplots(figsize=figsize)

        ax.text(
            0.5,
            0.5,
            "No species data available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

        ax.axis("off")
        return fig

    class_display = {
        "Mammalia": "Mammal",
        "Aves": "Bird",
    }

    fig, axes = plt.subplots(
        ncols=len(panels),
        figsize=(figsize[0] * len(panels), figsize[1]),
        squeeze=False,
    )

    axes = axes.flatten()
    # Letters only make sense when comparing two or more class panels.
    show_letters = bool(panel_letters) and len(panels) > 1

    for index, (ax, (class_name, data, color)) in enumerate(
        zip(
            axes,
            panels,
        )
    ):

        positions = np.arange(len(data))

        ax.barh(
            positions,
            data["records"],
            color=color,
            edgecolor="#333333",
            linewidth=0.6,
        )

        # One tick per bar, so every species is named.
        ax.set_yticks(positions)
        ax.set_yticklabels(data["species"])
        ax.set_ylim(-0.7, len(positions) - 0.3)

        max_records = float(data["records"].max())
        step = _nice_tick_step(max_records)
        x_max = int(np.ceil(max_records / step) * step) if max_records > 0 else step

        ax.set_xlim(0, x_max)
        ax.set_xticks(np.arange(0, x_max + 1, step))
        ax.spines["bottom"].set_bounds(0, x_max)

        ax.set_xlabel(
            "Number of records",
            fontfamily=font_family,
            fontsize=12,
        )

        ax.set_ylabel(
            class_display.get(class_name, class_name),
            fontfamily=font_family,
            fontsize=14,
            fontweight="bold",
            labelpad=10,
        )

        ax.tick_params(
            axis="y",
            length=0,
            labelsize=12,
        )

        ax.tick_params(
            axis="x",
            rotation=x_label_rotation,
            labelsize=11,
        )

        for label in ax.get_xticklabels():
            label.set_fontfamily(font_family)

        # Scientific names are conventionally italicised.
        for label in ax.get_yticklabels():
            label.set_fontfamily(font_family)
            label.set_fontstyle("italic")

        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)

        ax.set_axisbelow(True)

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.4,
        )

        if show_letters:
            # Above the panel, taking its x from the class name (y-axis label)
            # so the letter lines up with it however wide the species names are.
            ax.annotate(
                chr(ord("A") + index),
                xy=(0.5, 1.02),
                xycoords=(ax.yaxis.label, "axes fraction"),
                ha="center",
                va="bottom",
                fontsize=16,
                fontweight="bold",
                fontfamily=font_family,
                annotation_clip=False,
            )


    plt.tight_layout()

    return fig


def plot_top_species_by_sensor(
    camera_df: pd.DataFrame,
    bio_df: pd.DataFrame,
    *,
    top_n: int = 10,
):
    """
    Return top species plots for each sensor.
    """

    classes = {
        "Mammalia": CLASS_COLORS["Mammalia"],
        "Aves": CLASS_COLORS["Aves"],
    }

    return {
        "camera": plot_top_species(
            camera_df,
            classes=classes,
            top_n=top_n,
        ),
        "bioacoustic": plot_top_species(
            bio_df,
            classes=classes,
            top_n=top_n,
        ),
    }


def iucn_bar_plot(
    df: pd.DataFrame,
    *,
    class_col="class",
    species_col="species",
    iucn_col="iucn_status",
    rank_col=None,
    exclude_statuses=None,
    status_order=None,
    class_order=None,
    color_map=IUCN_COLOR_MAP,
    legend_title="IUCN Status",
    font_family="Arial",
    figsize=(6.2, 3.8),
    return_summary=False,
):

    if df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(
            0.5,
            0.5,
            "No eDNA records available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.axis("off")
        return fig


    work = df[
        [class_col, species_col, iucn_col]
        + ([rank_col] if rank_col else [])
    ].copy()


    work.columns = (
        ["class", "species", "iucn"]
        + (["rank"] if rank_col else [])
    )


    # clean
    work = work.dropna(subset=["species", "iucn"])

    work["class"] = (
        work["class"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    work["species"] = work["species"].astype(str).str.strip()
    work["iucn"] = work["iucn"].astype(str).str.strip()


    if rank_col:
        work = work[
            work["rank"].str.lower()
            == "species"
        ]


    if exclude_statuses:
        work = work[
            ~work["iucn"].isin(exclude_statuses)
        ]


    if work.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(
            0.5,
            0.5,
            "No species-level taxa available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.axis("off")
        return fig


    # standardise IUCN labels
    work["iucn"] = work["iucn"].replace({
        "Least concern": "Least Concern",
        "Near threatened": "Near Threatened",
        "Data deficient": "Data Deficient",
        "Critically endangered": "Critically Endangered",
        "Not evaluated": "Not Evaluated",
        "NE": "Not Evaluated",
    })


    summary = (
        work.drop_duplicates(
            ["class", "species", "iucn"]
        )
        .groupby(["class", "iucn"])
        .size()
        .unstack(fill_value=0)
    )


    if class_order:
        summary = summary.reindex(
            class_order,
            fill_value=0,
        )


    if status_order:
        summary = summary[
            [
                x for x in status_order
                if x in summary.columns
            ]
        ]


    fig, ax = plt.subplots(
        figsize=figsize,
        facecolor="white",
    )


    summary.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=[
            color_map.get(
                c,
                "#bdbdbd",
            )
            for c in summary.columns
        ],
        edgecolor="#333333",
        linewidth=0.5,
    )


    ax.set_ylabel(
        "Number of unique species",
        fontfamily=font_family,
    )

    ax.set_xlabel("")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)


    ax.tick_params(
        axis="x",
        rotation=45,
        length=0,
    )

    legend = ax.legend(
        title=legend_title,
        frameon=False,
    )

    if legend:
        legend.get_title().set_fontfamily(
            font_family
        )


    fig.tight_layout()

    if return_summary:
        return fig, summary.reset_index()

    return fig

# ---------------------------------------------------------------------------
# Accumulation / eDNA stacks / report figure export
# ---------------------------------------------------------------------------

PLOT_COLORS = list(CLASS_COLORS.values())

def _timestamp_column(df: pd.DataFrame) -> str | None:
    for col in [
        "timestamp",
        "observation_timestamp",
        "segment_start_timestamp",
        "segment_timestamp",
        "media_file_timestamp",
        "project_system_record_start_timestamp",
    ]:
        if col in df.columns:
            return col
    return None

def _apply_minimal_axes_style(ax, *, grid_axis: str | None = "y"):
    if grid_axis is not None:
        ax.grid(axis=grid_axis, alpha=0.25)
        ax.set_axisbelow(True)
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)

def _filter_by_class(df: pd.DataFrame, class_name: str) -> pd.DataFrame:
    class_series = _taxonomic_class_series(df).astype(str).str.strip().str.lower()
    target = class_name.strip().lower()
    aliases = {
        "mammalia": ["mammalia", "mammal"],
        "aves": ["aves", "bird", "avian"],
    }
    tokens = aliases.get(target, [target])
    mask = class_series.apply(lambda value: any(token in value for token in tokens))
    return df[mask].copy()

def _plot_species_accumulation_for_groups(
    observations_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    groups: tuple[tuple[str, str], tuple[str, str]] = (("Mammalia", "Mammal"), ("Aves", "Bird")),
    *,
    effort_label: str = "Sampling days",
):
    # Keep one shared effort timeline across classes so panel A/B x-axes are comparable.
    shared_stations = _clip_station_windows_to_observation_range(stations_df, observations_df)

    panels: list[tuple[str, pd.DataFrame, str]] = []
    for idx, (class_name, display_name) in enumerate(groups):
        class_df = _filter_by_class(observations_df, class_name)
        if class_df.empty:
            continue
        curve = _incidence_species_accumulation_curve(
            class_df,
            shared_stations,
            clip_stations_to_observations=False,
        )
        if curve.empty:
            continue
        panels.append((chr(ord("A") + idx), curve, display_name))

    if not panels:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No mammal or bird accumulation data available", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        _apply_minimal_axes_style(ax, grid_axis=None)
        plt.tight_layout()
        return fig

    fig, axes = plt.subplots(ncols=len(panels), figsize=(7 * len(panels), 5), sharey=False)
    axes_list = np.atleast_1d(axes)
    show_letters = len(panels) > 1
    shared_x_max = max(float(curve["x"].max()) for _, curve, _ in panels)

    for ax, (label, curve, display_name) in zip(axes_list, panels):
        color = PLOT_COLORS[0] if display_name == "Mammal" else PLOT_COLORS[1]
        x_vals = curve["x"].to_numpy(dtype=float)
        mean_vals = curve["mean"].to_numpy(dtype=float)

        ax.fill_between(
            x_vals,
            curve["lower"].to_numpy(dtype=float),
            curve["upper"].to_numpy(dtype=float),
            color=color,
            alpha=0.18,
            linewidth=0,
        )
        ax.plot(x_vals, mean_vals, color=color, linewidth=2)
        # Reference point: richness observed at the full sampling effort.
        ax.plot(x_vals[-1], mean_vals[-1], marker="o", markersize=5, color=color, zorder=3)
        if show_letters:
            ax.text(-0.10, 1.04, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=14, fontweight="bold", clip_on=False)
        ax.set_xlabel(effort_label)
        ax.set_ylabel("Species richness")
        ax.set_title(display_name)
        ax.set_xlim(0.0, max(1.0, shared_x_max))

        upper = float(curve["upper"].max()) if not curve.empty else 0.0
        ax.set_ylim(0, upper * 1.05 if upper > 0 else 1)
        _apply_minimal_axes_style(ax, grid_axis="both")

    plt.tight_layout()
    return fig

def plot_species_accumulation_mammal_bird_by_sensor(
    camera_df: pd.DataFrame,
    bio_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    *,
    include_unobserved_stations: bool = False,
) -> dict[str, plt.Figure]:
    """Return A/B mammal-vs-bird accumulation figures for camera and bioacoustic."""
    camera_stations = _filter_stations_for_sensor(
        stations_df,
        camera_df,
        include_unobserved_stations=include_unobserved_stations,
    )
    bio_stations = _filter_stations_for_sensor(
        stations_df,
        bio_df,
        include_unobserved_stations=include_unobserved_stations,
    )
    return {
        "camera": _plot_species_accumulation_for_groups(
            camera_df,
            camera_stations,
            effort_label="Camera trap days",
        ),
        "bioacoustic": _plot_species_accumulation_for_groups(
            bio_df,
            bio_stations,
            effort_label="Bioacoustic days",
        ),
    }

def _edna_class_rank_summary(
    edna_df: pd.DataFrame,
    *,
    class_col: str | None = None,
    rank_col: str | None = None,
    taxon_col: str | None = None,
    count_col: str | None = None,
) -> pd.DataFrame:
    """Build class/rank/count summary from either raw or pre-aggregated eDNA data."""
    if edna_df.empty:
        return pd.DataFrame(columns=["resolved_class", "resolved_rank", "unique_taxa"])

    work = edna_df.copy()

    # Case 1: caller already provides aggregated class/rank/count table.
    if class_col and rank_col and count_col and {class_col, rank_col, count_col}.issubset(work.columns):
        out = work[[class_col, rank_col, count_col]].copy()
        out.columns = ["resolved_class", "resolved_rank", "unique_taxa"]
        out["resolved_class"] = out["resolved_class"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
        out["resolved_rank"] = out["resolved_rank"].fillna("Order").astype(str).str.strip().str.title()
        out["resolved_rank"] = out["resolved_rank"].replace({"Higher": "Order", "Order_Or_Higher": "Order"})
        out["unique_taxa"] = pd.to_numeric(out["unique_taxa"], errors="coerce").fillna(0).astype(int)
        return out.groupby(["resolved_class", "resolved_rank"], as_index=False)["unique_taxa"].sum()

    # Case 2: infer summary from raw records.
    class_source = class_col if class_col and class_col in work.columns else None
    if class_source is None:
        for candidate in ["Class", "class", "class_", "taxonomic_class", "class_name", "taxon_class"]:
            if candidate in work.columns:
                class_source = candidate
                break

    if class_source is None:
        resolved_class = pd.Series(["Unknown"] * len(work), index=work.index, dtype="object")
    else:
        resolved_class = work[class_source].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    rank_source = rank_col if rank_col and rank_col in work.columns else None
    if rank_source is None:
        for candidate in ["taxon_rank", "updated_taxon_rank_final", "updated_taxon_rank"]:
            if candidate in work.columns:
                rank_source = candidate
                break

    if rank_source is not None:
        resolved_rank = work[rank_source].fillna("Order").astype(str).str.strip().str.title()
    else:
        resolved_rank = pd.Series(["Order"] * len(work), index=work.index, dtype="object")

    resolved_rank = resolved_rank.replace({"Higher": "Order", "Order_Or_Higher": "Order"})

    if rank_source is None:
        # Derive lowest identification rank when explicit rank column is not present.
        # Apply coarse → fine so the finest filled taxonomy field wins.
        # Do not treat ``label`` alone as species: eDNA labels are often genus /
        # family / order names when ``species`` is blank.
        def _filled(cols: list[str]) -> pd.Series:
            values = pd.Series([""] * len(work), index=work.index, dtype="object")
            for c in cols:
                if c not in work.columns:
                    continue
                vals = work[c].fillna("").astype(str).str.strip()
                values = values.mask(values == "", vals)
            return values != ""

        has_family = _filled(["Family", "family"])
        has_genus = _filled(["Genus", "genus"])
        has_species = _filled(["taxon_name", "Species", "species"])
        if "label" in work.columns:
            # Free-text labels may be binomials even when ``species`` is absent.
            labels = work["label"].fillna("").astype(str).str.strip()
            binomial = labels.str.contains(r"\s+", regex=True) & (labels != "")
            has_species = has_species | binomial

        resolved_rank.loc[has_family] = "Family"
        resolved_rank.loc[has_genus] = "Genus"
        resolved_rank.loc[has_species] = "Species"

    if taxon_col and taxon_col in work.columns:
        resolved_taxon = work[taxon_col].fillna("").astype(str).str.strip()
    else:
        resolved_taxon = pd.Series([""] * len(work), index=work.index, dtype="object")
        for candidate in ["taxon_name", "Species", "species", "label", "Genus", "genus", "Family", "family", "Order", "order"]:
            if candidate not in work.columns:
                continue
            vals = work[candidate].fillna("").astype(str).str.strip()
            resolved_taxon = resolved_taxon.mask(resolved_taxon == "", vals)
        resolved_taxon = resolved_taxon.mask(resolved_taxon == "", resolved_class)

    out = pd.DataFrame(
        {
            "resolved_class": resolved_class,
            "resolved_rank": resolved_rank,
            "resolved_taxon": resolved_taxon,
        }
    )
    out = out[(out["resolved_class"] != "") & (out["resolved_taxon"] != "")]

    uniq = out.drop_duplicates(["resolved_class", "resolved_rank", "resolved_taxon"])
    summary = (
        uniq.groupby(["resolved_class", "resolved_rank"], as_index=False)
        .size()
        .rename(columns={"size": "unique_taxa"})
    )
    return summary

def _stacked_bar_layout(n_categories: int) -> tuple[float, float]:
    """Return ``(bar_width, category_step)`` for compact stacked class bars.

    Bars stay narrow, and category centres are packed closer than the default
    matplotlib step of 1.0 so gaps (e.g. Mammalia–Aves) do not dominate.
    """
    n = max(0, int(n_categories))
    if n <= 1:
        return 0.22, 1.0
    # ~0.08 data-unit gap between bar edges; bars about 1/4 of a default slot.
    return 0.24, 0.32


def _stacked_bar_width(n_categories: int) -> float:
    """Narrower bars when few x-axis categories so 1–2 classes are not oversized."""
    return _stacked_bar_layout(n_categories)[0]


def _draw_stacked_class_bars(
    ax,
    pivot: pd.DataFrame,
    colors: dict[str, str],
    *,
    ylabel: str,
    legend_title: str,
    font_family: str,
    y_tick_step: int,
    x_label_rotation: float,
    show_frame: bool = False,
    bar_width: float | None = None,
    category_step: float | None = None,
    edgecolor: str | None = None,
    linewidth: float = 0.5,
) -> None:
    """Draw class-indexed stacked bars (columns = stack segments, bottom → top).

    Default style matches the eDNA stacked figure: left y-axis spine only, no
    outer box, class labels under each bar. When ``show_frame`` is True, draw a
    full outer box. Pass ``edgecolor`` so light fills (e.g. IUCN Not Evaluated
    white) remain visible. Bar width and category spacing shrink automatically
    when there are few x-axis classes unless overridden.
    """
    default_width, default_step = _stacked_bar_layout(len(pivot.index))
    width = float(bar_width) if bar_width is not None else default_width
    step = float(category_step) if category_step is not None else default_step
    n = len(pivot.index)
    positions = np.arange(n, dtype=float) * step
    labels = [str(label) for label in pivot.index]
    bottom = np.zeros(n, dtype=float)
    for segment in pivot.columns:
        values = pivot[segment].to_numpy(dtype=float)
        fill = colors.get(segment, "#bdbdbd")
        # White / near-white IUCN fills need a stroke or they vanish on white.
        segment_edge = edgecolor
        if segment_edge is None and str(fill).lower() in {"#ffffff", "white", "#fff"}:
            segment_edge = "#333333"
        ax.bar(
            positions,
            values,
            bottom=bottom,
            width=width,
            color=fill,
            edgecolor=segment_edge,
            linewidth=linewidth if segment_edge else 0.0,
            label=segment,
            clip_on=False,
        )
        bottom += values

    if n:
        # Keep a wider data window than the packed bar cluster so bars read as
        # narrow (tight xlim would stretch them across the axes again).
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        left = -0.55
        right = max(float(n) - 0.35, float(positions[-1]) + 1.2)
        ax.set_xlim(left, right)

    max_total = float(pivot.sum(axis=1).max()) if not pivot.empty else 0.0
    y_max = int(np.ceil(max_total / float(y_tick_step)) * y_tick_step) if max_total > 0 else y_tick_step
    ax.set_yticks(np.arange(0, y_max + 1, y_tick_step))

    ax.set_ylabel(ylabel, fontfamily=font_family)
    ax.set_xlabel("")
    if show_frame:
        ax.set_ylim(0, y_max)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("#222222")
            ax.spines[side].set_linewidth(0.9)
    else:
        # Small lower padding preserves the bottom bar edge without an x baseline.
        y_lower_pad = max(0.8, float(y_tick_step) * 0.04)
        ax.set_ylim(-y_lower_pad, y_max)
        ax.spines["left"].set_bounds(0, y_max)
        ax.spines["bottom"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax.tick_params(axis="x", length=0, rotation=x_label_rotation, labelsize=9)
    ax.tick_params(axis="y", labelsize=9)
    for label in ax.get_xticklabels():
        label.set_ha("right")
        label.set_rotation_mode("anchor")
        label.set_fontfamily(font_family)
    for label in ax.get_yticklabels():
        label.set_fontfamily(font_family)

    legend = ax.legend(
        title=legend_title,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=False,
        borderaxespad=0.0,
        prop={"family": font_family, "size": 8.5},
    )
    if legend is not None and legend.get_title() is not None:
        legend.get_title().set_fontfamily(font_family)
        legend.get_title().set_fontsize(9)

    ax.figure.subplots_adjust(left=0.12, right=0.98, bottom=0.2, top=0.96)


def plot_edna_records(
    edna_df: pd.DataFrame,
    *,
    class_col: str | None = None,
    rank_col: str | None = None,
    taxon_col: str | None = None,
    count_col: str | None = None,
    rank_order: list[str] | None = None,
    color_map: dict[str, str] | None = None,
    legend_title: str = "Identified to:",
    font_family: str = "Arial",
    figsize: tuple[float, float] = (5.2, 3.2),
    y_tick_step: int = 20,
    x_label_rotation: float = 45.0,
    return_summary: bool = False,
):
    """Plot compact stacked eDNA class-by-lowest-identification figure.

    The function accepts either:
    1. Raw eDNA records with taxonomic columns; or
    2. Pre-aggregated class/rank/count table (via class_col/rank_col/count_col).

    When ``return_summary=True``, returns a class-indexed summary table that
    includes rank counts and per-class percentages for each rank.
    """
    summary = _edna_class_rank_summary(
        edna_df,
        class_col=class_col,
        rank_col=rank_col,
        taxon_col=taxon_col,
        count_col=count_col,
    )

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")

    if summary.empty:
        ax.text(0.5, 0.5, "No eDNA records available", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ["top", "right", "left", "bottom"]:
            ax.spines[side].set_visible(False)
        if return_summary:
            return fig, pd.DataFrame()
        return fig

    rank_order_use = rank_order if rank_order is not None else ["Order", "Family", "Genus", "Species"]
    colors_use = color_map if color_map is not None else {
        "Order": "#304E4F",
        "Family": "#F5F5DC",
        "Genus": "#DDA0DD",
        "Species": "#76EEC6",
    }

    summary["resolved_rank"] = summary["resolved_rank"].astype(str).str.title().replace({"Higher": "Order"})
    available_ranks = summary["resolved_rank"].unique().tolist()
    ordered_ranks = [r for r in rank_order_use if r in available_ranks] + [
        r for r in available_ranks if r not in rank_order_use
    ]

    pivot = (
        summary.pivot_table(
            index="resolved_class",
            columns="resolved_rank",
            values="unique_taxa",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(columns=ordered_ranks, fill_value=0)
    )
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]

    _draw_stacked_class_bars(
        ax,
        pivot,
        colors_use,
        ylabel="Number of unique taxa",
        legend_title=legend_title,
        font_family=font_family,
        y_tick_step=y_tick_step,
        x_label_rotation=x_label_rotation,
    )

    if return_summary:
        summary_out = pivot.copy()
        totals = summary_out.sum(axis=1).astype(float)
        summary_out["Total"] = totals.astype(int)
        for rank in ordered_ranks:
            pct_col = f"{rank} (%)"
            summary_out[pct_col] = np.where(
                totals > 0,
                (summary_out[rank].astype(float) / totals) * 100.0,
                0.0,
            ).round(1)
        return fig, summary_out
    return fig

def plot_edna_unique_taxa_stacked(edna_df: pd.DataFrame):
    """Backward-compatible wrapper for legacy eDNA stacked figure calls."""
    return plot_edna_records(edna_df)


def normalise_iucn_category(value: object) -> str:
    """Full IUCN category name; blank statuses become ``Not Evaluated``.

    Accepts abbreviations (``LC``, ``EN``) and any casing of the full names.
    Unrecognised text is returned stripped but otherwise unchanged.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Not Evaluated"
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null", "<na>"}:
        return "Not Evaluated"
    return IUCN_CATEGORY_BY_KEY.get(text.lower(), text)


def species_by_class_and_iucn(
    observations: pd.DataFrame,
    *,
    species_col: str = "species",
    class_col: str = "class",
    iucn_col: str = "iucn_redlist_status",
) -> pd.DataFrame:
    """Count unique named species per taxonomic class and IUCN category.

    Each species is counted once; when its records disagree, an assessed
    status wins over a blank one. Returns columns ``class``, ``iucn``,
    ``n_species``.
    """
    columns = ["class", "iucn", "n_species"]
    if observations is None or observations.empty or species_col not in observations.columns:
        return pd.DataFrame(columns=columns)
    work = pd.DataFrame(
        {
            "species": observations[species_col].fillna("").astype(str).str.strip(),
            "class": (
                observations[class_col].fillna("").astype(str).str.strip()
                if class_col in observations.columns
                else ""
            ),
            "iucn": (
                observations[iucn_col].map(normalise_iucn_category)
                if iucn_col in observations.columns
                else "Not Evaluated"
            ),
        }
    )
    work = work[work["species"] != ""]
    if work.empty:
        return pd.DataFrame(columns=columns)
    work["class"] = work["class"].replace("", "Unknown")
    work = (
        work.assign(_unassessed=work["iucn"] == "Not Evaluated")
        .sort_values("_unassessed", kind="stable")
        .drop_duplicates("species")
    )
    return (
        work.groupby(["class", "iucn"], as_index=False)
        .size()
        .rename(columns={"size": "n_species"})[columns]
    )


def plot_species_by_iucn(
    observations: pd.DataFrame,
    *,
    species_col: str = "species",
    class_col: str = "class",
    iucn_col: str = "iucn_redlist_status",
    legend_title: str = "IUCN Red List Status",
    font_family: str = "Arial",
    figsize: tuple[float, float] = (5.2, 3.2),
    y_tick_step: int | None = None,
    x_label_rotation: float = 45.0,
    return_summary: bool = False,
):
    """Stacked bars of unique species per class, split by IUCN Red List category.

    Styled to match :func:`plot_edna_records`. Classes are sorted by total
    species; ``y_tick_step`` defaults to a 1-2-5 step for the tallest bar.
    When ``return_summary=True``, also returns the class × category pivot.
    """
    summary = species_by_class_and_iucn(
        observations, species_col=species_col, class_col=class_col, iucn_col=iucn_col
    )
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")

    if summary.empty:
        ax.text(0.5, 0.5, "No named species available", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ["top", "right", "left", "bottom"]:
            ax.spines[side].set_visible(False)
        if return_summary:
            return fig, pd.DataFrame()
        return fig

    present = summary["iucn"].unique().tolist()
    ordered = [c for c in IUCN_CATEGORY_ORDER if c in present] + [
        c for c in present if c not in IUCN_CATEGORY_ORDER
    ]
    pivot = summary.pivot_table(
        index="class", columns="iucn", values="n_species", aggfunc="sum", fill_value=0
    ).reindex(columns=ordered, fill_value=0)
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]
    pivot.columns.name = None

    step = y_tick_step or _nice_tick_step(float(pivot.sum(axis=1).max()), n_ticks_target=4)
    _draw_stacked_class_bars(
        ax,
        pivot,
        IUCN_COLOR_MAP,
        ylabel="Number of species",
        legend_title=legend_title,
        font_family=font_family,
        y_tick_step=step,
        x_label_rotation=x_label_rotation,
        edgecolor="#333333",
    )
    if return_summary:
        return fig, pivot
    return fig

def _build_all_device_days(stations_df: pd.DataFrame) -> pd.DataFrame:
    if stations_df.empty or "device_id" not in stations_df.columns:
        return pd.DataFrame(columns=["device_id", "date"])

    start_candidates = [
        "project_system_record_start_timestamp",
        "installation_timestamp",
        "deployment_timestamp",
        "start_timestamp",
        "start_time",
    ]
    end_candidates = [
        "project_system_record_end_timestamp",
        "removal_timestamp",
        "retrieval_timestamp",
        "end_timestamp",
        "end_time",
    ]

    start_col = next((c for c in start_candidates if c in stations_df.columns), None)
    end_col = next((c for c in end_candidates if c in stations_df.columns), None)
    if start_col is None or end_col is None:
        return pd.DataFrame(columns=["device_id", "date"])

    def _as_day(series: pd.Series) -> pd.Series:
        return pd.to_datetime(series, errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()

    work = stations_df[["device_id", start_col, end_col]].copy()
    work[start_col] = _as_day(work[start_col])
    work[end_col] = _as_day(work[end_col])

    rows: list[pd.DataFrame] = []
    for _, row in work.iterrows():
        start = row[start_col]
        end = row[end_col]
        if pd.isna(start) or pd.isna(end) or end < start:
            continue
        dates = pd.date_range(start, end, freq="D")
        rows.append(pd.DataFrame({"device_id": row["device_id"], "date": dates}))

    if not rows:
        return pd.DataFrame(columns=["device_id", "date"])

    return pd.concat(rows, ignore_index=True).drop_duplicates(["device_id", "date"])

def _clip_station_windows_to_observation_range(
    stations_df: pd.DataFrame,
    observations_df: pd.DataFrame,
) -> pd.DataFrame:
    """Clip station deployment windows to observed date ranges per device.

    This prevents inflated effort when a station end date is open-ended
    (for example, far-future placeholders) while observations are only present
    for a shorter period.
    """
    if stations_df.empty:
        return stations_df

    ts_col = _timestamp_column(observations_df)
    if ts_col is None or "device_id" not in observations_df.columns:
        return stations_df

    start_candidates = [
        "project_system_record_start_timestamp",
        "installation_timestamp",
        "deployment_timestamp",
        "start_timestamp",
        "start_time",
    ]
    end_candidates = [
        "project_system_record_end_timestamp",
        "removal_timestamp",
        "retrieval_timestamp",
        "end_timestamp",
        "end_time",
    ]

    start_col = next((c for c in start_candidates if c in stations_df.columns), None)
    end_col = next((c for c in end_candidates if c in stations_df.columns), None)
    if start_col is None or end_col is None:
        return stations_df

    obs = observations_df[["device_id", ts_col]].copy()
    obs["device_id"] = obs["device_id"].astype(str).str.strip()
    obs["_obs_date"] = pd.to_datetime(obs[ts_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    obs = obs.dropna(subset=["_obs_date"])
    if obs.empty:
        return stations_df

    obs_range = (
        obs.groupby("device_id", as_index=False)
        .agg(_obs_min=("_obs_date", "min"), _obs_max=("_obs_date", "max"))
    )

    out = stations_df.copy()
    out["device_id"] = out["device_id"].astype(str).str.strip()
    out = out.merge(obs_range, on="device_id", how="left")

    start = pd.to_datetime(out[start_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    end = pd.to_datetime(out[end_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()

    obs_min = pd.to_datetime(out["_obs_min"], errors="coerce")
    obs_max = pd.to_datetime(out["_obs_max"], errors="coerce")

    clipped_start = start.copy()
    clipped_end = end.copy()

    mask_min = obs_min.notna() & clipped_start.notna()
    clipped_start.loc[mask_min] = clipped_start.loc[mask_min].where(
        clipped_start.loc[mask_min] >= obs_min.loc[mask_min],
        obs_min.loc[mask_min],
    )

    mask_max = obs_max.notna() & clipped_end.notna()
    clipped_end.loc[mask_max] = clipped_end.loc[mask_max].where(
        clipped_end.loc[mask_max] <= obs_max.loc[mask_max],
        obs_max.loc[mask_max],
    )

    out[start_col] = clipped_start
    out[end_col] = clipped_end

    valid = out[start_col].notna() & out[end_col].notna() & (out[end_col] >= out[start_col])
    out = out[valid].copy()
    return out.drop(columns=["_obs_min", "_obs_max"], errors="ignore")

def _incidence_frequency_vector(observations_df: pd.DataFrame, stations_df: pd.DataFrame) -> list[int]:
    """Build iNEXT-style incidence frequency vector: [n_sampling_units, species frequencies...]."""
    all_days = _build_all_device_days(stations_df)
    n_days = len(all_days)
    if n_days == 0:
        return [0]

    ts_col = _timestamp_column(observations_df)
    species_col = "common_name" if "common_name" in observations_df.columns else "species"
    if ts_col is None or "device_id" not in observations_df.columns or species_col not in observations_df.columns:
        return [n_days]

    obs = observations_df[["device_id", ts_col, species_col]].copy()
    obs["date"] = pd.to_datetime(obs[ts_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    obs["species"] = obs[species_col].fillna("").astype(str).str.strip()
    obs = obs.dropna(subset=["date"])
    obs = obs[obs["species"] != ""]
    if obs.empty:
        return [n_days]

    obs_days = obs[["device_id", "date", "species"]].drop_duplicates()
    merged = all_days.merge(obs_days, on=["device_id", "date"], how="inner")
    if merged.empty:
        return [n_days]

    freq = (
        merged.groupby("species", as_index=False)
        .size()
        .rename(columns={"size": "fq"})
        .sort_values("species")
    )
    values = [int(n_days)] + [int(v) for v in freq["fq"].tolist() if int(v) > 0]
    return values if values else [n_days]

def _inext_curve_via_r(freq_vector: list[int], endpoint: int) -> pd.DataFrame | None:
    """Run R iNEXT to get q=0 size-based curve and confidence bounds."""
    if endpoint <= 0:
        return pd.DataFrame(columns=["x", "mean", "lower", "upper"])
    if shutil.which("Rscript") is None:
        return None

    script = """
    suppressPackageStartupMessages({
      library(iNEXT)
      library(jsonlite)
    })
    freq <- c(__FREQ__)
    out <- iNEXT(freq, endpoint=__ENDPOINT__, datatype='incidence_freq', se=TRUE, conf=0.95)
    est <- out$iNextEst$size_based
    est <- est[est$q == 0, c('t', 'qD', 'qD.LCL', 'qD.UCL')]
    names(est) <- c('x', 'mean', 'lower', 'upper')
    cat(toJSON(est, dataframe='rows', auto_unbox=TRUE))
    """.replace("__FREQ__", ",".join(str(v) for v in freq_vector)).replace("__ENDPOINT__", str(int(endpoint)))

    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as fh:
        fh.write(script)
        r_path = fh.name

    try:
        proc = subprocess.run(
            ["Rscript", r_path],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return None
        payload = proc.stdout.strip()
        if not payload:
            return None
        data = json.loads(payload)
        out = pd.DataFrame(data)
        if out.empty:
            return pd.DataFrame(columns=["x", "mean", "lower", "upper"])
        for col in ["x", "mean", "lower", "upper"]:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out = out.dropna(subset=["x", "mean", "lower", "upper"]).sort_values("x").reset_index(drop=True)
        return out
    except Exception:
        return None
    finally:
        try:
            Path(r_path).unlink(missing_ok=True)
        except Exception:
            pass

def _filter_stations_for_sensor(
    stations_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    *,
    include_unobserved_stations: bool = False,
) -> pd.DataFrame:
    if stations_df.empty:
        return stations_df

    out = stations_df.copy()

    if "measurement_type" in out.columns and "measurement_type" in obs_df.columns:
        obs_types = set(obs_df["measurement_type"].dropna().astype(str).str.strip().str.lower().unique())
        if obs_types:
            station_types = out["measurement_type"].astype(str).str.strip().str.lower()
            out = out[station_types.isin(obs_types)].copy()

    # Optionally limit station effort to devices that occur in observations.
    # Keeping unobserved stations includes zero-detection effort in accumulation
    # curves, which is appropriate for effort accounting in some workflows.
    if (not include_unobserved_stations) and "device_id" in out.columns and "device_id" in obs_df.columns:
        obs_devices = set(obs_df["device_id"].dropna().astype(str).str.strip())
        if obs_devices:
            out = out[out["device_id"].astype(str).str.strip().isin(obs_devices)].copy()

    return out

def _effort_grid(n_units: int, n_points: int = 160) -> np.ndarray:
    """Effort values to evaluate a rarefaction curve on, always including 0 and n_units."""
    if n_units <= n_points:
        return np.arange(0, n_units + 1)
    grid = np.linspace(0.0, float(n_units), num=n_points).round().astype(int)
    return np.unique(np.concatenate(([0], grid, [n_units])))


def _expected_richness(incidence_counts: np.ndarray, n_units: int, grid: np.ndarray) -> np.ndarray:
    """Sample-based rarefaction: expected species richness for t of n_units samples.

    Uses the analytical form (Chao et al. 2014): with ``Y_i`` sampling units
    containing species ``i``, the chance of missing that species in ``t`` units
    is ``C(T - Y_i, t) / C(T, t)``, so expected richness is the sum of detection
    probabilities. Evaluated through log-factorials to stay stable for large
    effort.
    """
    counts = np.asarray(incidence_counts, dtype=int)
    counts = counts[counts > 0]
    if n_units <= 0 or counts.size == 0:
        return np.zeros(len(grid), dtype=float)

    log_factorial = np.concatenate(([0.0], np.cumsum(np.log(np.arange(1, n_units + 1, dtype=float)))))
    absent = (n_units - counts)[:, None]
    t = np.asarray(grid, dtype=int)[None, :]

    # Species i can only be missed entirely while t <= T - Y_i.
    reachable = t <= absent
    log_miss = np.where(
        reachable,
        log_factorial[np.where(reachable, absent, 0)]
        - log_factorial[np.where(reachable, absent - t, 0)]
        - log_factorial[n_units]
        + log_factorial[n_units - t],
        -np.inf,
    )
    return (1.0 - np.exp(log_miss)).sum(axis=0)


def _bootstrap_richness_se(
    incidence_counts: np.ndarray,
    n_units: int,
    grid: np.ndarray,
    *,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Standard error of the rarefaction curve, via the iNEXT bootstrap scheme.

    Resampling the observed sampling units cannot produce more species than were
    seen, which pins the upper bound to the estimate at full effort. Instead this
    follows Chao et al. (2014): observed species get coverage-corrected detection
    probabilities, the undetected species implied by the Chao2 estimate share the
    leftover probability mass, and each replicate redraws incidences from that
    community.
    """
    counts = np.asarray(incidence_counts, dtype=float)
    counts = counts[counts > 0]
    if counts.size == 0 or n_units <= 0 or n_bootstrap <= 1:
        return np.zeros(len(grid), dtype=float)

    units = float(n_units)
    q1 = float(np.count_nonzero(counts == 1))
    q2 = float(np.count_nonzero(counts == 2))
    if q2 > 0:
        f0 = (units - 1) / units * q1 * q1 / (2 * q2)
    else:
        f0 = (units - 1) / units * q1 * (q1 - 1) / 2
    f0 = max(f0, 0.0)

    detection = counts / units
    undetected_share = np.power(1.0 - detection, units)
    unseen_mass = q1 / units * (units * f0 / (units * f0 + q1)) if q1 > 0 and f0 > 0 else 0.0
    spread = float(np.sum(detection * undetected_share))
    correction = unseen_mass / spread if spread > 0 else 0.0

    probs = np.clip(detection * (1.0 - correction * undetected_share), 1e-12, 1.0)
    n_unseen = int(np.ceil(f0))
    if n_unseen > 0 and unseen_mass > 0:
        probs = np.concatenate([probs, np.full(n_unseen, np.clip(unseen_mass / n_unseen, 1e-12, 1.0))])

    rng = np.random.default_rng(seed)
    replicates = np.empty((n_bootstrap, len(grid)), dtype=float)
    for i in range(n_bootstrap):
        replicates[i] = _expected_richness(rng.binomial(n_units, probs), n_units, grid)
    return replicates.std(axis=0, ddof=1)


def _incidence_species_accumulation_curve(
    observations_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    *,
    n_bootstrap: int = 200,
    random_seed: int = 42,
    use_r_inext: bool = False,
    clip_stations_to_observations: bool = True,
) -> pd.DataFrame:
    """Compute incidence-based accumulation by unique device-day effort with CI."""
    if clip_stations_to_observations:
        stations_df = _clip_station_windows_to_observation_range(stations_df, observations_df)

    # Optional R iNEXT path (disabled by default to keep plotting Python-only).
    if use_r_inext:
        freq_vector = _incidence_frequency_vector(observations_df, stations_df)
        endpoint = int(freq_vector[0]) if freq_vector else 0
        inext_curve = _inext_curve_via_r(freq_vector, endpoint=endpoint)
        if inext_curve is not None:
            return inext_curve

    all_days = _build_all_device_days(stations_df)
    if all_days.empty:
        return pd.DataFrame(columns=["x", "mean", "lower", "upper"])

    samples = all_days.drop_duplicates(["device_id", "date"]).reset_index(drop=True)
    n_units = len(samples)

    def _flat_curve() -> pd.DataFrame:
        grid = _effort_grid(n_units)
        zeros = np.zeros(len(grid), dtype=float)
        return pd.DataFrame({"x": grid, "mean": zeros, "lower": zeros, "upper": zeros})

    ts_col = _timestamp_column(observations_df)
    species_col = "common_name" if "common_name" in observations_df.columns else "species"
    if ts_col is None or "device_id" not in observations_df.columns or species_col not in observations_df.columns:
        return _flat_curve()

    obs = observations_df[["device_id", ts_col, species_col]].copy()
    obs["date"] = pd.to_datetime(obs[ts_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    obs["species"] = obs[species_col].fillna("").astype(str).str.strip()
    obs = obs.dropna(subset=["date"])
    obs = obs[obs["species"] != ""]
    if obs.empty or n_units == 0:
        return _flat_curve()

    # Species-by-sampling-unit incidence matrix over the effort timeline.
    obs_unique = obs[["device_id", "date", "species"]].drop_duplicates()
    samples = samples.reset_index(names="_unit")
    merged = obs_unique.merge(samples, on=["device_id", "date"], how="inner")
    if merged.empty:
        return _flat_curve()

    incidence = (
        pd.crosstab(merged["species"], merged["_unit"])
        .reindex(columns=range(n_units), fill_value=0)
        .to_numpy()
        > 0
    )

    grid = _effort_grid(n_units)
    counts = incidence.sum(axis=1)
    mean = _expected_richness(counts, n_units, grid)
    se = _bootstrap_richness_se(counts, n_units, grid, n_bootstrap=n_bootstrap, seed=random_seed)

    return pd.DataFrame(
        {
            "x": grid,
            "mean": mean,
            "lower": np.clip(mean - 1.96 * se, 0.0, None),
            "upper": mean + 1.96 * se,
        }
    )

def _canonical_measurement_type(value: object) -> str:
    mt = str(value).strip().lower().replace("_", " ")
    if mt in {"camera", "camera trap", "image"}:
        return "Camera"
    if mt in {"bioacoustic", "audio", "bio acoustic"}:
        return "Bioacoustic"
    if mt in {"edna", "e dna"}:
        return "eDNA"
    if mt == "all":
        return "all"
    return str(value).strip()


def _filter_stations_by_sensor(stations_df: pd.DataFrame, measurement_type: str) -> pd.DataFrame:
    if measurement_type == "all" or stations_df.empty or "measurement_type" not in stations_df.columns:
        return stations_df
    wanted = _canonical_measurement_type(measurement_type)
    types = stations_df["measurement_type"].map(_canonical_measurement_type)
    return stations_df[types == wanted].copy()


def _ordered_class_levels(camera_df: pd.DataFrame, bio_df: pd.DataFrame) -> list[str]:
    classes = pd.concat(
        [_taxonomic_class_series(camera_df), _taxonomic_class_series(bio_df)],
        ignore_index=True,
    )
    classes = classes.fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    unique_classes = classes.unique().tolist()

    def _rank(name: str) -> tuple[int, str]:
        lower = str(name).strip().lower()
        if any(token in lower for token in ["mammalia", "mammal"]):
            return (0, lower)
        if any(token in lower for token in ["aves", "bird", "avian"]):
            return (1, lower)
        return (2, lower)

    return sorted(unique_classes, key=_rank)


def _empty_figure(message: str, *, figsize=(8, 8)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)
    return fig


def figure_group_slug(value: object) -> str:
    """Lowercase hyphenated id for a figure group, e.g. ``"North Block"`` → ``"north-block"``."""
    return re.sub(r"[^a-z0-9]+", "-", str(value).strip().lower()).strip("-") or "group"


def group_figure_key(group: object, key: str) -> str:
    """Key under which :func:`save_all_figures` returns a per-group figure."""
    return f"{figure_group_slug(group)}/{key}"


def save_all_figures(
    bundle,
    output_dir: str | Path,
    *,
    top_n: int = 10,
    dpi: int = 300,
    project_boundary: str | Path | gpd.GeoDataFrame | None = None,
    sensor_types: list[str] | tuple[str, ...] | None = None,
    logo_path: str | Path | None = None,
    filename_prefix: str | None = None,
    group_col: str | None = None,
    client: str | None = None,
) -> dict[str, str]:
    """Generate and save project figures using the plotters in this module.

    Only emits figures for sensors present in ``sensor_types`` (or
    ``bundle.sensor_types`` when omitted). Sensors / frames with no data are
    skipped with a terminal warning — empty placeholder figures are not written.

    When ``filename_prefix`` is set, files are named
    ``{prefix}_{key}.png``; dict keys remain the logical ``key``.

    When ``group_col`` names a column of ``bundle.stations`` (e.g. ``"project"``
    from :func:`~naturecubepy.analysis.combine_bundles`), sampling maps and
    deployment timelines are drawn once per group instead of for all stations
    together. Those figures are keyed by :func:`group_figure_key` and saved as
    ``{prefix}_{group slug}_{key}.png``. Rows of ``project_boundary`` are
    matched to groups by the same column when it is present. Species figures
    always cover the whole bundle.
    """
    selected = set(sensor_types or getattr(bundle, "sensor_types", ("camera", "bioacoustic", "edna")))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}
    prefix = f"{filename_prefix}_" if filename_prefix else ""

    def _path(key: str) -> Path:
        return out / f"{prefix}{key.replace('/', '_')}.png"

    def _skip(key: str, reason: str) -> None:
        print(f"Warning: {reason}; not writing figure '{key}'.")
        path = _path(key)
        if path.exists():
            path.unlink()

    def _save(key: str, fig) -> None:
        path = _path(key)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        saved[key] = str(path)

    all_stations = bundle.stations
    station_groups: list[tuple[str | None, pd.DataFrame]] = [(None, all_stations)]
    group_boundaries: dict[str | None, object] = {None: project_boundary}
    if group_col and all_stations is not None and group_col in all_stations.columns:
        labels = all_stations[group_col].astype(str)
        station_groups = [
            (group, all_stations[labels == group])
            for group in dict.fromkeys(all_stations[group_col].dropna().astype(str))
        ]
        boundary = project_boundary
        if isinstance(boundary, (str, Path)):
            try:
                boundary = gpd.read_file(str(boundary))
            except Exception:
                boundary = project_boundary  # station_map reports the read error
        for group, _ in station_groups:
            if isinstance(boundary, gpd.GeoDataFrame) and group_col in boundary.columns:
                subset = boundary[boundary[group_col].astype(str) == group]
                group_boundaries[group] = None if subset.empty else subset
            else:
                group_boundaries[group] = boundary

    map_specs = [("all_sampling_locations", "all")]
    if "camera" in selected:
        map_specs.append(("camera_sampling_locations", "Camera"))
    if "bioacoustic" in selected:
        map_specs.append(("bioacoustic_sampling_locations", "Bioacoustic"))
    if "edna" in selected:
        map_specs.append(("edna_sampling_locations", "eDNA"))

    timeline_specs = []
    if "camera" in selected:
        timeline_specs.append(("timeline_camera_trap_activity", "Camera"))
    if "bioacoustic" in selected:
        timeline_specs.append(("timeline_bioacoustic_activity", "Bioacoustic"))

    for group, group_stations in station_groups:
        label = "" if group is None else f" in {group}"

        def _key(key: str) -> str:
            return key if group is None else group_figure_key(group, key)

        for key, sensor in map_specs:
            stations = (
                group_stations
                if sensor == "all"
                else _filter_stations_by_sensor(group_stations, sensor)
            )
            if stations is None or stations.empty:
                _skip(_key(key), f"no sampling locations for {sensor}{label}")
                continue
            try:
                fig = station_map(
                    stations,
                    measurement_type="all",
                    project_boundary=group_boundaries[group],
                    logo_path=logo_path,
                    client=client,
                    size_by_records=(sensor != "all"),
                )
            except Exception as exc:
                _skip(_key(key), f"could not build sampling map for {sensor}{label} ({exc})")
                continue
            _save(_key(key), fig)

        for key, sensor in timeline_specs:
            subset = _filter_stations_by_sensor(group_stations, sensor)
            if subset is None or subset.empty:
                _skip(_key(key), f"no {sensor} timeline data{label}")
                continue
            try:
                fig, _ = camera_activity_timeline(subset)
            except Exception as exc:
                _skip(_key(key), f"could not build {sensor} timeline{label} ({exc})")
                continue
            _save(_key(key), fig)

    method_frames: dict[str, pd.DataFrame] = {}
    if "camera" in selected and bundle.camera is not None and not bundle.camera.empty:
        method_frames["camera"] = bundle.camera
    if (
        "bioacoustic" in selected
        and bundle.bioacoustic is not None
        and not bundle.bioacoustic.empty
    ):
        method_frames["bioacoustic"] = bundle.bioacoustic
    if "edna" in selected:
        if bundle.edna is not None and not bundle.edna.empty:
            method_frames["edna"] = bundle.edna
        elif "measurement_type" in bundle.all_species.columns:
            edna_from_all = bundle.all_species[
                bundle.all_species["measurement_type"].map(_canonical_measurement_type)
                == "eDNA"
            ]
            if not edna_from_all.empty:
                method_frames["edna"] = edna_from_all

    # Replace legacy per-sensor class figures with one stacked monitoring-type figure.
    for legacy_key in ("species_per_class_camera", "species_per_class_bioacoustic"):
        legacy_path = _path(legacy_key)
        if legacy_path.exists():
            print(f"Warning: removing stale figure '{legacy_key}' (replaced by species_per_method).")
            legacy_path.unlink()

    if method_frames:
        _save(
            "species_per_method",
            records_species_by_monitoring_type(
                method_frames,
                class_colors=CLASS_COLORS,
            ),
        )
    else:
        _skip("species_per_method", "no observation data for monitoring-type figure")

    if "camera" in selected or "bioacoustic" in selected:
        cam_obs = bundle.camera if "camera" in selected else pd.DataFrame()
        bio_obs = bundle.bioacoustic if "bioacoustic" in selected else pd.DataFrame()
        accumulation_figs = plot_species_accumulation_mammal_bird_by_sensor(
            cam_obs,
            bio_obs,
            bundle.stations,
        )
        if "camera" in selected:
            key = "species_accumulation_mammal_bird_camera"
            if cam_obs.empty:
                _skip(key, "no camera observation data for accumulation figure")
                plt.close(accumulation_figs["camera"])
            else:
                _save(key, accumulation_figs["camera"])
        elif "camera" in accumulation_figs:
            plt.close(accumulation_figs["camera"])
        if "bioacoustic" in selected:
            key = "species_accumulation_mammal_bird_bioacoustic"
            if bio_obs.empty:
                _skip(key, "no bioacoustic observation data for accumulation figure")
                plt.close(accumulation_figs["bioacoustic"])
            else:
                _save(key, accumulation_figs["bioacoustic"])
        elif "bioacoustic" in accumulation_figs:
            plt.close(accumulation_figs["bioacoustic"])

        top_figs = plot_top_species_by_sensor(cam_obs, bio_obs, top_n=top_n)
        if "camera" in selected:
            key = "top_mammal_bird_species_camera"
            if cam_obs.empty:
                _skip(key, "no camera observation data for top-species figure")
                plt.close(top_figs["camera"])
            else:
                _save(key, top_figs["camera"])
        elif "camera" in top_figs:
            plt.close(top_figs["camera"])
        if "bioacoustic" in selected:
            key = "top_mammal_bird_species_bioacoustic"
            if bio_obs.empty:
                _skip(key, "no bioacoustic observation data for top-species figure")
                plt.close(top_figs["bioacoustic"])
            else:
                _save(key, top_figs["bioacoustic"])
        elif "bioacoustic" in top_figs:
            plt.close(top_figs["bioacoustic"])

    if "edna" in selected:
        key = "edna_unique_taxa_stacked"
        if bundle.edna is not None and not bundle.edna.empty:
            edna_df = bundle.edna
        elif "measurement_type" in bundle.all_species.columns:
            edna_df = bundle.all_species[
                bundle.all_species["measurement_type"].map(_canonical_measurement_type) == "eDNA"
            ]
        else:
            edna_df = pd.DataFrame()
        if edna_df.empty:
            _skip(key, "no eDNA observation data")
        else:
            _save(key, plot_edna_unique_taxa_stacked(edna_df))

    if "camera" in selected:
        key = "iucn_species_camera"
        if species_by_class_and_iucn(bundle.camera).empty:
            _skip(key, "no named camera species for IUCN figure")
        else:
            _save(key, plot_species_by_iucn(bundle.camera))

    # Drop stale figures for sensors that are no longer selected / had no data.
    sensor_figure_keys = {
        "camera": (
            "camera_sampling_locations",
            "timeline_camera_trap_activity",
            "species_accumulation_mammal_bird_camera",
            "top_mammal_bird_species_camera",
            "iucn_species_camera",
        ),
        "bioacoustic": (
            "bioacoustic_sampling_locations",
            "timeline_bioacoustic_activity",
            "species_accumulation_mammal_bird_bioacoustic",
            "top_mammal_bird_species_bioacoustic",
        ),
        "edna": (
            "edna_sampling_locations",
            "edna_unique_taxa_stacked",
        ),
    }
    for sensor, keys in sensor_figure_keys.items():
        if sensor in selected:
            continue
        for key in keys:
            if key in saved:
                continue
            path = _path(key)
            if path.exists():
                print(f"Warning: removing stale figure '{key}' (no {sensor} data).")
                path.unlink()

    return saved
