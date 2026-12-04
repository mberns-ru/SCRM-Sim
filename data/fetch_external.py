"""Download the public data behind three risk drivers into tidy caches in data/raw/.

This is the only script in the project that uses the network. It writes:
    data/raw/gpr_monthly.csv    Caldara & Iacoviello country GPR index, supplier countries only
    data/raw/gdacs_events.csv   GDACS Orange/Red alerts (EQ, TC, FL, VO, WF) since 2021-01-01
    data/raw/gdacs_tc_footprints.json   each cyclone's wind footprint polygon (winds >= 60 km/h),
                                        only when risk.external.USE_TC_FOOTPRINTS is True
    data/raw/fda_import_alert_66_40.csv every firm on the FDA Import Alert 66-40 Red List since
                                        mid-2019 (live page plus monthly Wayback Machine snapshots)
    data/raw/SOURCES.json       source URLs, download time, citations and row counts

The caches run past the 260 history weeks (into 2026) so the forecast year can be backtested
later; data/generate_data.py only reads the history weeks.

Run from the project root, then regenerate the dataset:
    python data/fetch_external.py               # all sources
    python data/fetch_external.py --only fda    # or just some of them: gpr, gdacs, fda
    python data/generate_data.py
"""

import io
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from risk import external as ext  # noqa: E402

USER_AGENT = "SupplyRiskDemo/1.0 (supply chain risk analytics prototype; python-requests)"
REQUEST_DELAY_S = 1.5  # pause between GDACS requests
TIMEOUT_S = 60

GPR_PAGE = "https://www.matteoiacoviello.com/gpr.htm"
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
GPR_CITATION = (
    "Caldara, Dario and Matteo Iacoviello (2022), \"Measuring Geopolitical Risk,\" American Economic "
    "Review, 112(4), pp. 1194-1225. Data downloaded from https://www.matteoiacoviello.com/gpr.htm on {date}."
)
GPR_FIRST_MONTH = "1985-01-01"  # the country indexes start here

GDACS_SEARCH = "https://www.gdacs.org/gdacsapi/api/Events/geteventlist/search"
GDACS_CITATION = (
    "GDACS, Global Disaster Alert and Coordination System, a cooperation framework of the United "
    "Nations and the European Commission. Event search API, https://www.gdacs.org/gdacsapi/, "
    "accessed {date}."
)
GDACS_EVENT = "https://www.gdacs.org/gdacsapi/api/Events/geteventdata"
GDACS_GEOMETRY = "https://www.gdacs.org/gdacsapi/api/polygons/getgeometry"
GDACS_FROM = date(2021, 1, 1)
GDACS_PAGE_SIZE = 100  # API maximum

FDA_ALERT_URL = "https://www.accessdata.fda.gov/cms_ia/importalert_189.html"  # Import Alert 66-40
FDA_CITATION = (
    "U.S. Food and Drug Administration, Import Alert 66-40, \"Detention Without Physical Examination "
    "of Drugs From Firms Which Have Not Met Drug GMPs,\" Red List, {url}, accessed {date}; earlier "
    "versions from the Internet Archive Wayback Machine (https://web.archive.org)."
)
WAYBACK_CDX = "https://web.archive.org/cdx/search/cdx"
WAYBACK_SNAPSHOT = "https://web.archive.org/web/{timestamp}id_/{url}"  # id_ = the page as archived
FDA_SNAPSHOTS_FROM = "201906"  # a year before the first history week, for the 12-month window

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT


def fetch_gpr() -> pd.DataFrame:
    resp = session.get(GPR_URL, timeout=TIMEOUT_S)
    resp.raise_for_status()
    raw = pd.read_excel(io.BytesIO(resp.content), engine="xlrd")
    missing = [c for c in ["month", *ext.GPR_COLUMNS] if c not in raw.columns]
    if missing:
        raise RuntimeError(f"GPR export no longer has columns {missing}; check {GPR_PAGE}")
    gpr = raw[["month", *ext.GPR_COLUMNS]].copy()
    gpr["month"] = pd.to_datetime(gpr["month"])
    gpr = gpr[gpr["month"] >= GPR_FIRST_MONTH].dropna(how="all", subset=ext.GPR_COLUMNS)
    gpr["month"] = gpr["month"].dt.strftime("%Y-%m-%d")
    return gpr.round(6).reset_index(drop=True)


def gdacs_page(start: date, end: date, page: int) -> list[dict]:
    params = {
        "eventlist": ";".join(ext.GDACS_EVENT_TYPES),
        "alertlevel": ";".join(ext.GDACS_ALERT_LEVELS),
        "fromDate": start.isoformat(),
        "toDate": end.isoformat(),
        "pageSize": GDACS_PAGE_SIZE,
        "pageNumber": page,
    }
    resp = session.get(GDACS_SEARCH, params=params, timeout=TIMEOUT_S)
    if resp.status_code in (204, 404):  # the API answers an empty page this way
        return []
    resp.raise_for_status()
    return resp.json().get("features", [])


def fetch_gdacs() -> pd.DataFrame:
    """Serial, paged requests, one calendar year at a time, with a pause between requests."""
    rows = []
    today = date.today()
    for year in range(GDACS_FROM.year, today.year + 1):
        start, end = date(year, 1, 1), min(date(year, 12, 31), today)
        page = 1
        while True:
            features = gdacs_page(start, end, page)
            print(f"  GDACS {year} page {page}: {len(features)} events")
            for f in features:
                p = f["properties"]
                lon, lat = f["geometry"]["coordinates"][:2]
                rows.append(
                    {
                        "eventtype": p["eventtype"],
                        "eventid": p["eventid"],
                        "episodeid": p.get("episodeid"),
                        "name": p.get("name"),
                        "alertlevel": p["alertlevel"],
                        "country": p.get("country"),
                        "iso3": p.get("iso3"),
                        "fromdate": p["fromdate"][:10],
                        "todate": p["todate"][:10],
                        "lat": round(float(lat), 4),
                        "lon": round(float(lon), 4),
                    }
                )
            time.sleep(REQUEST_DELAY_S)
            if len(features) < GDACS_PAGE_SIZE:
                break
            page += 1
    events = pd.DataFrame(rows)
    # An event can appear in two yearly windows (it spans New Year) or as several episodes:
    # keep one row per event with its full active window and highest alert.
    events["alert_rank"] = events["alertlevel"].map({"Orange": 1, "Red": 2})
    events = events.sort_values(["eventtype", "eventid", "alert_rank", "episodeid"])
    agg = events.groupby(["eventtype", "eventid"], as_index=False).agg(
        name=("name", "last"),
        alertlevel=("alertlevel", "last"),
        country=("country", "last"),
        iso3=("iso3", "last"),
        fromdate=("fromdate", "min"),
        todate=("todate", "max"),
        lat=("lat", "last"),
        lon=("lon", "last"),
    )
    agg = agg[agg["todate"] >= GDACS_FROM.isoformat()]
    return agg.sort_values(["fromdate", "eventtype", "eventid"], ignore_index=True)


def get_json(url: str, params: dict, attempts: int = 3):
    """GET with a pause before every request and a few retries: the GDACS polygon service
    sometimes answers 400 "internal error" or times out, then works on a later try."""
    for attempt in range(1, attempts + 1):
        time.sleep(REQUEST_DELAY_S * attempt**2)
        try:
            resp = session.get(url, params=params, timeout=TIMEOUT_S)
            if resp.ok:
                return resp.json()
        except requests.RequestException:
            pass
    return None


def fetch_tc_footprints(events: pd.DataFrame) -> tuple[dict, list]:
    """Wind footprint (Poly_Green, winds of 60 km/h or more along the whole track) of every cyclone,
    from its latest episode. Returns {eventid: geometry} and the eventids that could not be fetched,
    which fall back to the radius rule."""
    footprints, missing = {}, []
    cyclones = events[events["eventtype"] == "TC"]
    for i, eventid in enumerate(cyclones["eventid"], 1):
        detail = get_json(GDACS_EVENT, {"eventtype": "TC", "eventid": eventid})
        geometry = None
        if detail:
            episode = detail["properties"]["episodeid"]  # the latest episode has the full track
            shapes = get_json(GDACS_GEOMETRY, {"eventtype": "TC", "eventid": eventid, "episodeid": episode})
            for feature in (shapes or {}).get("features", []):
                if feature["properties"].get("Class") == ext.TC_FOOTPRINT_CLASS:
                    geometry = round_coordinates(feature["geometry"])
        if geometry:
            footprints[str(eventid)] = geometry
        else:
            missing.append(int(eventid))
        print(f"  cyclone {i}/{len(cyclones)} {eventid}: {'footprint' if geometry else 'MISSING'}")
    return footprints, missing


def get_text(url: str, params: dict | None = None, attempts: int = 3) -> str | None:
    """Like get_json, for HTML and plain text (the Wayback Machine is slow and sometimes times out)."""
    for attempt in range(1, attempts + 1):
        time.sleep(REQUEST_DELAY_S * attempt**2)
        try:
            resp = session.get(url, params=params, timeout=TIMEOUT_S * 3)
            if resp.ok:
                return resp.content.decode("utf-8", errors="replace")
        except requests.RequestException:
            pass
    return None


def fetch_fda_import_alert() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Every firm that has been on the Import Alert 66-40 Red List since mid-2019: the live page plus
    one archived snapshot per month. The live page alone would miss firms that were listed and
    later removed. Returns the firms, the snapshot timestamps used and those that failed."""
    cdx = get_text(WAYBACK_CDX, {"url": FDA_ALERT_URL.split("://")[1], "from": FDA_SNAPSHOTS_FROM,
                                 "filter": "statuscode:200", "collapse": "timestamp:6", "fl": "timestamp"})
    if cdx is None:
        raise RuntimeError("The Wayback Machine snapshot index could not be downloaded; try again later")
    timestamps = cdx.split()
    frames, used, failed = [], [], []
    for i, ts in enumerate(timestamps, 1):
        page = get_text(WAYBACK_SNAPSHOT.format(timestamp=ts, url=FDA_ALERT_URL))
        firms = ext.parse_import_alert(page) if page else pd.DataFrame()
        if firms.empty:  # a failed download or an error page archived in place of the alert
            failed.append(ts)
        else:
            used.append(ts)
            frames.append(firms.assign(seen=pd.Timestamp(ts[:8]).strftime("%Y-%m-%d")))
        print(f"  snapshot {i}/{len(timestamps)} {ts[:8]}: {len(firms)} firms")
    live = get_text(FDA_ALERT_URL)
    current = ext.parse_import_alert(live) if live else pd.DataFrame()
    if current.empty:
        raise RuntimeError(f"Could not read the live Red List at {FDA_ALERT_URL}")
    print(f"  live page: {len(current)} firms")
    frames.append(current.assign(seen=date.today().isoformat()))

    key = ["firm", "region_country", "date_published"]  # a firm listed again gets a new date
    allf = pd.concat(frames, ignore_index=True)
    allf["firm"] = allf["firm"].str.strip()
    firms = allf.groupby(key, as_index=False).agg(
        city=("city", "last"), iso3=("iso3", "last"), first_seen=("seen", "min"), last_seen=("seen", "max")
    )
    on_now = set(map(tuple, current[key].to_numpy()))
    firms["on_current_list"] = [tuple(r) in on_now for r in firms[key].to_numpy()]
    cols = ["firm", "city", "region_country", "iso3", "date_published", "first_seen", "last_seen", "on_current_list"]
    return firms[cols].sort_values(["date_published", "firm"], ignore_index=True), used, failed


def round_coordinates(geometry: dict, digits: int = 3) -> dict:
    """Round polygon coordinates (about 100 m at 3 decimals) to keep the cache small."""
    def walk(c):
        return [round(v, digits) for v in c] if isinstance(c[0], (int, float)) else [walk(x) for x in c]
    return {"type": geometry["type"], "coordinates": walk(geometry["coordinates"])}


SOURCES_ALL = ["gpr", "gdacs", "fda"]


def main(only: list[str] | None = None) -> None:
    """Refresh the caches named in `only` (default: all) and their SOURCES.json entries; the
    other caches and entries are left as they are."""
    only = only or SOURCES_ALL
    ext.RAW_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    stamp, day = now.isoformat(timespec="seconds"), now.date().isoformat()
    sources = json.loads(ext.SOURCES_FILE.read_text(encoding="utf-8")) if ext.SOURCES_FILE.exists() else {}

    if "gpr" in only:
        print("Downloading the GPR index ...")
        gpr = fetch_gpr()
        gpr.to_csv(ext.GPR_FILE, index=False, lineterminator="\n")
        print(f"  {len(gpr)} months, {gpr['month'].iloc[0]} to {gpr['month'].iloc[-1]}")
        sources[ext.GPR_FILE.name] = {
            "source_url": GPR_URL,
            "source_page": GPR_PAGE,
            "downloaded_at_utc": stamp,
            "citation": GPR_CITATION.format(date=day),
            "columns": {"month": "first day of the month"}
            | {c: f"Country GPR, percent of articles ({c[-3:]})" for c in ext.GPR_COLUMNS},
            "rows": len(gpr),
            "coverage": [gpr["month"].iloc[0], gpr["month"].iloc[-1]],
        }

    if "gdacs" in only:
        print("Downloading GDACS alerts ...")
        gdacs = fetch_gdacs()
        gdacs.to_csv(ext.GDACS_FILE, index=False, lineterminator="\n")
        print(f"  {len(gdacs)} events, {gdacs['fromdate'].min()} to {gdacs['todate'].max()}")
        sources[ext.GDACS_FILE.name] = {
            "source_url": GDACS_SEARCH,
            "query": {
                "eventlist": ";".join(ext.GDACS_EVENT_TYPES),
                "alertlevel": ";".join(ext.GDACS_ALERT_LEVELS),
                "fromDate": GDACS_FROM.isoformat(),
                "toDate": day,
            },
            "downloaded_at_utc": stamp,
            "citation": GDACS_CITATION.format(date=day),
            "notes": "One row per event (episodes merged): earliest fromdate, latest todate, highest "
            "alert level. lat/lon is the GDACS event point (epicentre, storm point or centroid).",
            "rows": len(gdacs),
            "rows_by_type": gdacs["eventtype"].value_counts().sort_index().to_dict(),
            "coverage": [gdacs["fromdate"].min(), gdacs["todate"].max()],
        }
        if ext.USE_TC_FOOTPRINTS:
            print("Downloading cyclone wind footprints ...")
            footprints, missing = fetch_tc_footprints(gdacs)
            with open(ext.TC_FOOTPRINT_FILE, "w", encoding="utf-8", newline="\n") as f:
                json.dump(footprints, f, separators=(",", ":"), sort_keys=True)
            print(f"  {len(footprints)} footprints, {len(missing)} missing (those use the radius rule)")
            sources[ext.TC_FOOTPRINT_FILE.name] = {
                "source_url": GDACS_GEOMETRY,
                "downloaded_at_utc": stamp,
                "citation": GDACS_CITATION.format(date=day),
                "notes": f"Cyclone wind footprints: the {ext.TC_FOOTPRINT_CLASS} polygon (winds of 60 km/h "
                "or more along the whole track) from each cyclone's latest episode, keyed by eventid; "
                "coordinates rounded to 3 decimals. Cyclones listed in missing_eventids had no footprint "
                "and use the radius rule.",
                "rows": len(footprints),
                "missing_eventids": missing,
            }

    if "fda" in only:
        print("Downloading FDA Import Alert 66-40 (live page and Wayback Machine snapshots) ...")
        firms, used, failed = fetch_fda_import_alert()
        firms.to_csv(ext.FDA_FILE, index=False, lineterminator="\n")
        print(f"  {len(firms)} firm listings, {firms['on_current_list'].sum()} on the list today")
        sources[ext.FDA_FILE.name] = {
            "source_url": FDA_ALERT_URL,
            "archive_index": WAYBACK_CDX,
            "downloaded_at_utc": stamp,
            "citation": FDA_CITATION.format(url=FDA_ALERT_URL, date=day),
            "notes": "One row per Red List listing (firm, address, date FDA listed it), merged from the "
            "live page and one Wayback Machine snapshot per month, so firms removed since are kept. "
            "first_seen/last_seen are the first and last snapshot that show the listing. A firm listed "
            "and removed between two snapshots is missed. iso3 is filled for the supplier countries only.",
            "rows": len(firms),
            "rows_on_current_list": int(firms["on_current_list"].sum()),
            "rows_by_iso3": firms.loc[firms["iso3"] != "", "iso3"].value_counts().sort_index().to_dict(),
            "snapshots_used": used,
            "snapshots_failed": failed,
            "coverage": [firms["date_published"].min(), firms["date_published"].max()],
        }

    with open(ext.SOURCES_FILE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(sources, f, indent=2)
    print(f"Updated {', '.join(only)} in {ext.RAW_DIR}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=SOURCES_ALL, help="refresh only these sources")
    main(parser.parse_args().only)
