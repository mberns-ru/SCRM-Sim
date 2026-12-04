"""Real public data behind three Bayesian-network root nodes: geopolitical risk, natural hazards
and regulatory risk.

Pure functions only: no network access and no Streamlit. `data/fetch_external.py` downloads the
sources into `data/raw/`; `data/generate_data.py` reads those caches and uses the functions
here to turn them into weekly supplier states. Everything downstream of these roots
(disruptions, quality, deliveries, stockouts) is still simulated from the ground-truth CPTs.

Sources
- Geopolitical risk: Caldara & Iacoviello (2022), "Measuring Geopolitical Risk," AER 112(4),
  country-specific monthly index (share of newspaper articles about geopolitical tension that
  mention the country). https://www.matteoiacoviello.com/gpr.htm
- Natural hazards: GDACS (Global Disaster Alert and Coordination System) Orange and Red alerts.
  https://www.gdacs.org/gdacsapi/
- Regulatory risk: FDA Import Alert 66-40, "Detention Without Physical Examination of Drugs From
  Firms Which Have Not Met Drug GMPs": the firms on its Red List and the date each was listed,
  from the live page plus Internet Archive snapshots (so firms removed since are still counted).
  https://www.accessdata.fda.gov/cms_ia/importalert_189.html
"""

import html
import json
import re

import numpy as np
import pandas as pd

from risk import network as net

RAW_DIR = net.DATA_DIR / "raw"
GPR_FILE = RAW_DIR / "gpr_monthly.csv"
GDACS_FILE = RAW_DIR / "gdacs_events.csv"
TC_FOOTPRINT_FILE = RAW_DIR / "gdacs_tc_footprints.json"
FDA_FILE = RAW_DIR / "fda_import_alert_66_40.csv"
SOURCES_FILE = RAW_DIR / "SOURCES.json"

# --- Geopolitical risk (GPR) -----------------------------------------------------------
# Each supplier's country, by ISO3 code; GPR column names are "GPRC_" + ISO3. All five
# countries have their own index in the GPR export, so no regional fallback is needed.
SUPPLIER_COUNTRY = {
    "SUP_API_A": "IND",  # Hyderabad, India
    "SUP_INT": "CHN",  # Shanghai, China
    "SUP_EXC": "POL",  # Kraków, Poland
    "SUP_INT_B": "ITA",  # Milan, Italy
    "SUP_PKG": "USA",  # Chicago, US
}
GPR_COLUMNS = [f"GPRC_{iso3}" for iso3 in dict.fromkeys(SUPPLIER_COUNTRY.values())]

# Each country is standardized against its own pre-sample history (the same 1985-2019 window
# the authors use to normalize the headline index), so "high" means high for that country.
# The index is a share of articles and is strongly right-skewed (skewness 1.7-4.9 over the
# baseline), so it is log-transformed first (skewness -0.1 to 0.9). Then
#   z < 1 -> low,  1 <= z < 2 -> medium,  z >= 2 -> high.
GPR_BASELINE = ("1985-01-01", "2019-12-01")
GPR_LOG_TRANSFORM = True
GPR_Z_CUTOFFS = (1.0, 2.0)

# --- Natural hazards (GDACS) -----------------------------------------------------------------
# Event types kept (earthquake, tropical cyclone, flood, volcano, wildfire) and alert levels.
# Droughts are left out: GDACS drought events cover whole regions for months, and a point
# radius cannot say whether one site was affected.
GDACS_EVENT_TYPES = ["EQ", "TC", "FL", "VO", "WF"]
GDACS_ALERT_LEVELS = ["Orange", "Red"]
# Every event type, cyclones included, uses a radius: the event's GDACS point (epicentre, storm
# point, flood or fire centroid) must lie within this distance of the city. These are judgment values, not
# calibrated. The starting values followed the project spec's examples for EQ, TC and FL (300, 500
# and 200 km: rough reach of strong shaking, a cyclone's wind field, a flood basin around its
# centroid), with VO and WF smaller (100 km) because ash fall and fire damage are more local.
# They were then widened: at the starting values only 20 of 1,300 supplier-weeks had a hazard,
# too few to learn the hazard CPT row. A wider radius also stands in for disruption that reaches a
# site indirectly (ports, roads, power, sub-suppliers), not only direct damage. EQ, FL, VO and WF
# are doubled. Cyclones get 700 km rather than 1,000: the GDACS storm point is one location
# (often near peak intensity), not the track, and at 1,000 km storms passing near Japan and
# Taiwan counted as hitting Shanghai.
HAZARD_RADIUS_KM = {"EQ": 600, "TC": 700, "FL": 400, "VO": 200, "WF": 200}
# Optional, switched off for now: tropical cyclones can instead use the storm's wind footprint,
# the GDACS polygon of winds of 60 km/h or more along the whole track (class Poly_Green;
# Poly_Orange and Poly_Red are the 90 and 120 km/h zones). It follows the real track, but
# downloading ~130 footprints is slow, so the radius rule is used. Set True, then run
# data/fetch_external.py and data/generate_data.py to switch it on.
USE_TC_FOOTPRINTS = False
TC_FOOTPRINT_CLASS = "Poly_Green"
EARTH_RADIUS_KM = 6371.0088


class MissingCacheError(FileNotFoundError):
    pass


def require_cache(path) -> None:
    if not path.exists():
        shown = path.relative_to(net.ROOT) if path.is_relative_to(net.ROOT) else path
        raise MissingCacheError(
            f"{shown} is missing. Run `python data/fetch_external.py` first "
            "to download the public data into data/raw/."
        )


# --- GPR transforms ------------------------------------------------------------------------
def standardize(series: pd.Series, baseline=GPR_BASELINE, log=GPR_LOG_TRANSFORM) -> pd.Series:
    """z-score of a monthly series (indexed by month) against its own baseline window."""
    x = np.log(series) if log else series
    base = x.loc[baseline[0] : baseline[1]]
    return (x - base.mean()) / base.std()


def discretize(z: pd.Series, cutoffs=GPR_Z_CUTOFFS) -> pd.Series:
    """Map z-scores to the BN states low / medium / high (lower cutoff inclusive of medium)."""
    states = net.BN_STATES["geopolitical_risk"]
    bins = np.digitize(z.to_numpy(), cutoffs)  # 0 below the first cutoff, 2 at or above the last
    return pd.Series(np.array(states)[bins], index=z.index, name=z.name)


def monthly_to_weekly(monthly: pd.Series, week_starts: pd.DatetimeIndex) -> np.ndarray:
    """Each week takes the value of the calendar month it starts in."""
    month_of_week = week_starts.to_period("M").to_timestamp()
    values = monthly.reindex(month_of_week)
    if values.isna().any():
        missing = sorted({d.strftime("%Y-%m") for d in month_of_week[values.isna().to_numpy()]})
        raise ValueError(f"GPR data has no value for month(s) {missing}")
    return values.to_numpy()


def gpr_states(gpr: pd.DataFrame, week_starts: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Weekly geopolitical_risk state per supplier, from the cached monthly GPR table."""
    gpr = gpr.set_index(pd.to_datetime(gpr["month"]))
    by_country = {}
    out = {}
    for sup, iso3 in SUPPLIER_COUNTRY.items():
        if iso3 not in by_country:
            col = f"GPRC_{iso3}"
            by_country[iso3] = monthly_to_weekly(discretize(standardize(gpr[col].rename(col))), week_starts)
        out[sup] = by_country[iso3]
    return out


# --- GDACS transforms ----------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; accepts scalars or numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def overlaps_weeks(start, end, week_starts: pd.DatetimeIndex) -> np.ndarray:
    """Boolean per week: does the event window [start, end] (inclusive dates) overlap the week
    [week_start, week_start + 7 days)?"""
    ws = week_starts.to_numpy()
    we = ws + np.timedelta64(7, "D")
    return (np.datetime64(start) < we) & (np.datetime64(end) >= ws)


def _in_ring(lon: float, lat: float, ring) -> bool:
    """Ray casting: is the point inside one closed ring of [lon, lat] pairs?"""
    inside = False
    for (x1, y1, *_), (x2, y2, *_) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def point_in_geometry(lat: float, lon: float, geometry: dict) -> bool:
    """Is (lat, lon) inside a GeoJSON Polygon or MultiPolygon? Holes (inner rings) are excluded.
    Coordinates are treated as planar lon/lat, fine away from the poles and the antimeridian."""
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    for outer, *holes in polygons:
        if _in_ring(lon, lat, outer) and not any(_in_ring(lon, lat, h) for h in holes):
            return True
    return False


def affects(event, lat: float, lon: float, footprints: dict) -> bool:
    """Does one GDACS event reach the site: inside the cyclone footprint if there is one, else
    within the type's radius of the event point."""
    footprint = footprints.get(str(event.eventid)) if event.eventtype == "TC" else None
    if footprint is not None:
        return point_in_geometry(lat, lon, footprint)
    return haversine_km(lat, lon, event.lat, event.lon) <= HAZARD_RADIUS_KM[event.eventtype]


def hazard_weeks(events: pd.DataFrame, lat: float, lon: float, week_starts: pd.DatetimeIndex,
                 footprints: dict | None = None) -> np.ndarray:
    """Boolean per week: a qualifying GDACS event that reaches the site was active."""
    footprints = footprints or {}
    ev = events[events["eventtype"].isin(GDACS_EVENT_TYPES) & events["alertlevel"].isin(GDACS_ALERT_LEVELS)]
    reaches = np.array([affects(e, lat, lon, footprints) for e in ev.itertuples()], dtype=bool)
    near = ev[reaches]
    hit = np.zeros(len(week_starts), dtype=bool)
    for start, end in zip(pd.to_datetime(near["fromdate"]), pd.to_datetime(near["todate"])):
        hit |= overlaps_weeks(start.normalize(), end.normalize(), week_starts)
    return hit


def hazard_states(events: pd.DataFrame, week_starts: pd.DatetimeIndex,
                  footprints: dict | None = None) -> dict[str, np.ndarray]:
    """Weekly natural_hazard state (yes/no) per supplier, from the cached GDACS events and
    cyclone footprints."""
    out = {}
    for sup in SUPPLIER_COUNTRY:
        _, lat, lon = net.NODE_LOCATIONS[sup]
        out[sup] = np.where(hazard_weeks(events, lat, lon, week_starts, footprints), "yes", "no")
    return out


# --- Regulatory risk (FDA Import Alert 66-40) ---------------------------------------------------
# A country's regulatory climate for drug manufacturing: how many of its firms FDA put on the
# Import Alert 66-40 Red List (drug GMP failures, shipments detained at the border) in the 12
# months before the week. The counts are small and Poland, Italy and the US are almost always zero,
# so a z-score against each country's history would not work; fixed cutoffs on the count do:
#   0-2 listings -> low,  3-9 -> medium,  10 or more -> high.
# With 2021-2025 data this keeps the EU and US low (a single listing does not move a country), while
# India and China pass through all three states (China is low in 2021-22, when FDA had paused
# foreign inspections). Cutoffs of 1 and 5 left India high in 232 of 260 weeks. Import alerts
# target foreign firms (one US firm was listed, in 2025), so domestic GMP problems, which show up
# as warning letters, are mostly not captured.
FDA_COUNTRY = {"CHINA": "CHN", "INDIA": "IND", "POLAND": "POL", "ITALY": "ITA", "UNITED STATES": "USA"}
FDA_WINDOW_DAYS = 365
FDA_COUNT_CUTOFFS = (3, 10)

_FDA_FIRM = re.compile(
    r'<div class="div-info">\s*<div class="div-name[^>]*>(.*?)</div>\s*'
    r'<div class="div-name[^>]*>\s*Date Published\s*:\s*(\d\d/\d\d/\d{4})\s*</div>\s*'
    r"<div[^>]*>(.*?)</div>",
    re.S,
)


def parse_import_alert(page: str) -> pd.DataFrame:
    """The firms on an import alert's Red List: one row per firm with its name, the last line of
    its address (region and country), the city, the ISO3 code when the country is one of ours,
    and the date FDA listed it. Works for the live page and for the older archived layout."""
    rows = []
    for name, published, address in _FDA_FIRM.findall(page):
        lines = [html.unescape(line).strip(" ,\t\r") for line in address.splitlines()]
        lines = [line for line in lines if line]
        last = lines[-1] if lines else ""
        iso3 = next((code for country, code in FDA_COUNTRY.items() if re.search(rf"\b{country}$", last)), "")
        rows.append(
            {
                "firm": " ".join(html.unescape(name).split()),
                "city": lines[-2] if len(lines) > 1 else "",
                "region_country": last,
                "iso3": iso3,
                "date_published": pd.to_datetime(published, format="%m/%d/%Y").strftime("%Y-%m-%d"),
            }
        )
    return pd.DataFrame(rows, columns=["firm", "city", "region_country", "iso3", "date_published"])


def listings_in_window(firms: pd.DataFrame, iso3: str, week_starts: pd.DatetimeIndex,
                       window_days: int = FDA_WINDOW_DAYS) -> np.ndarray:
    """Per week: firms in the country listed in the `window_days` before the week starts
    (listing date in (week_start - window, week_start])."""
    dates = np.sort(pd.to_datetime(firms.loc[firms["iso3"] == iso3, "date_published"]).to_numpy())
    ws = week_starts.to_numpy()
    upper = np.searchsorted(dates, ws, side="right")
    lower = np.searchsorted(dates, ws - np.timedelta64(window_days, "D"), side="right")
    return upper - lower


def regulatory_states(firms: pd.DataFrame, week_starts: pd.DatetimeIndex,
                      cutoffs=FDA_COUNT_CUTOFFS) -> dict[str, np.ndarray]:
    """Weekly regulatory_risk state (low / medium / high) per supplier, from its country's
    recent Import Alert 66-40 listings."""
    states = np.array(net.BN_STATES["regulatory_risk"])
    return {
        sup: states[np.digitize(listings_in_window(firms, iso3, week_starts), cutoffs)]
        for sup, iso3 in SUPPLIER_COUNTRY.items()
    }


def load_fda_cache(fda_file=FDA_FILE) -> pd.DataFrame:
    require_cache(fda_file)
    return pd.read_csv(fda_file, keep_default_na=False)


def load_caches(gpr_file=GPR_FILE, gdacs_file=GDACS_FILE, footprint_file=TC_FOOTPRINT_FILE,
                use_footprints=USE_TC_FOOTPRINTS):
    """The cached GPR table, GDACS events and cyclone footprints ({} when footprints are switched
    off), or a clear error telling the user to run the fetch script."""
    for path in (gpr_file, gdacs_file, *([footprint_file] if use_footprints else [])):
        require_cache(path)
    footprints = json.loads(footprint_file.read_text(encoding="utf-8")) if use_footprints else {}
    return pd.read_csv(gpr_file), pd.read_csv(gdacs_file), footprints
