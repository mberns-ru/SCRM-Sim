"""Tests for the public-data root nodes (risk/external.py). No network: unit tests use small
hand-built inputs, and the integration tests read the committed caches in data/raw/."""

import json

import numpy as np
import pandas as pd
import pytest

from risk import external as ext
from risk import network as net

HISTORY = pd.date_range(net.START_DATE, periods=net.N_WEEKS, freq="7D")


# --- GPR: standardize and discretize ----------------------------------------------------------
def monthly(values, start="2000-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"), dtype=float)


def test_standardize_uses_only_the_baseline_window():
    s = monthly([1, 2, 3, 100])  # the last month is outside the baseline
    z = ext.standardize(s, baseline=("2000-01-01", "2000-03-01"), log=False)
    assert z.iloc[:3].tolist() == pytest.approx([-1.0, 0.0, 1.0])
    assert z.iloc[3] == pytest.approx(98.0)  # (100 - mean 2) / sd 1


def test_standardize_log_transform():
    s = monthly([1, np.e, np.e**2])
    z = ext.standardize(s, baseline=("2000-01-01", "2000-03-01"), log=True)
    assert z.tolist() == pytest.approx([-1.0, 0.0, 1.0])


def test_discretize_cutoffs_are_inclusive_of_the_upper_state():
    z = pd.Series([-3.0, 0.0, 0.999, 1.0, 1.999, 2.0, 7.5])
    assert ext.discretize(z, cutoffs=(1.0, 2.0)).tolist() == [
        "low", "low", "low", "medium", "medium", "high", "high",
    ]


def test_monthly_to_weekly_uses_the_month_the_week_starts_in():
    m = monthly([10, 20], start="2021-01-01")
    weeks = pd.DatetimeIndex(["2021-01-25", "2021-02-01"])  # the first week runs into February
    assert ext.monthly_to_weekly(m, weeks).tolist() == [10, 20]


def test_monthly_to_weekly_fails_on_a_missing_month():
    with pytest.raises(ValueError, match="2021-03"):
        ext.monthly_to_weekly(monthly([1, 2], start="2021-01-01"), pd.DatetimeIndex(["2021-03-01"]))


def test_gpr_states_are_per_country_and_shared_within_a_country():
    months = pd.date_range("1985-01-01", "2021-12-01", freq="MS")
    rng = np.random.default_rng(0)
    gpr = pd.DataFrame({"month": months.strftime("%Y-%m-%d")})
    for col in ext.GPR_COLUMNS:
        gpr[col] = np.exp(rng.normal(0, 0.3, len(months)))
    gpr.loc[gpr["month"] >= "2021-01-01", "GPRC_CHN"] = 1e6  # extreme only for China in 2021
    weeks = pd.date_range("2021-01-04", periods=10, freq="7D")
    states = ext.gpr_states(gpr, weeks)
    assert set(states) == set(ext.SUPPLIER_COUNTRY)
    assert (states["SUP_INT"] == "high").all()
    assert set(states["SUP_API_A"]) <= {"low", "medium", "high"}


# --- GDACS: distance, overlap and the hazard rule ----------------------------------------------
def test_haversine_known_distances():
    assert ext.haversine_km(10, 20, 10, 20) == pytest.approx(0)
    assert ext.haversine_km(0, 0, 1, 0) == pytest.approx(111.19, abs=0.05)  # one degree of latitude
    assert ext.haversine_km(51.5074, -0.1278, 48.8566, 2.3522) == pytest.approx(343.5, abs=1)  # London-Paris
    np.testing.assert_allclose(ext.haversine_km(0, 0, np.array([0, 0]), np.array([1, -1])), [111.19, 111.19], atol=0.05)


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2021-01-01", "2021-01-03", False),  # ends the day before the week starts
        ("2021-01-01", "2021-01-04", True),  # ends on the week's first day
        ("2021-01-10", "2021-01-10", True),  # one-day event on the week's last day
        ("2021-01-11", "2021-01-20", False),  # starts the day after the week ends
        ("2020-12-01", "2021-02-01", True),  # covers the whole week
    ],
)
def test_overlaps_weeks_edges(start, end, expected):
    week = pd.DatetimeIndex(["2021-01-04"])  # Monday 4 Jan to Sunday 10 Jan
    assert ext.overlaps_weeks(pd.Timestamp(start), pd.Timestamp(end), week).tolist() == [expected]


def gdacs_event(eventtype="EQ", alert="Orange", lat=0.0, lon=0.0, start="2021-01-05", end="2021-01-06", eventid=1):
    return {"eventtype": eventtype, "eventid": eventid, "alertlevel": alert, "lat": lat, "lon": lon,
            "fromdate": start, "todate": end}


def test_hazard_weeks_radius_depends_on_event_type():
    weeks = pd.DatetimeIndex(["2021-01-04", "2021-01-11"])
    r = ext.HAZARD_RADIUS_KM
    assert r["FL"] < r["EQ"]
    lat_between = (r["FL"] + r["EQ"]) / 2 / 111.19  # north of the site, inside the EQ radius only
    eq = pd.DataFrame([gdacs_event("EQ", lat=lat_between)])  # counts
    fl = pd.DataFrame([gdacs_event("FL", lat=lat_between)])  # does not
    assert ext.hazard_weeks(eq, 0.0, 0.0, weeks).tolist() == [True, False]
    assert ext.hazard_weeks(fl, 0.0, 0.0, weeks).tolist() == [False, False]


def test_hazard_weeks_ignores_other_types_and_green_alerts():
    weeks = pd.DatetimeIndex(["2021-01-04"])
    events = pd.DataFrame([gdacs_event("DR"), gdacs_event("EQ", alert="Green")])
    assert not ext.hazard_weeks(events, 0.0, 0.0, weeks).any()


def test_hazard_weeks_marks_every_week_a_long_event_spans():
    weeks = pd.date_range("2021-01-04", periods=5, freq="7D")
    events = pd.DataFrame([gdacs_event("TC", start="2021-01-12", end="2021-01-25")])
    assert ext.hazard_weeks(events, 0.0, 0.0, weeks).tolist() == [False, True, True, True, False]


# --- Cyclone footprints ------------------------------------------------------------------------------
def square(lon0, lat0, size):
    return [[lon0, lat0], [lon0 + size, lat0], [lon0 + size, lat0 + size], [lon0, lat0 + size], [lon0, lat0]]


def test_point_in_polygon_with_a_hole_and_a_multipolygon():
    donut = {"type": "Polygon", "coordinates": [square(0, 0, 10), square(4, 4, 2)]}
    assert ext.point_in_geometry(lat=1, lon=1, geometry=donut)
    assert not ext.point_in_geometry(lat=5, lon=5, geometry=donut)  # in the hole
    assert not ext.point_in_geometry(lat=11, lon=5, geometry=donut)  # outside
    two = {"type": "MultiPolygon", "coordinates": [[square(0, 0, 1)], [square(20, 20, 1)]]}
    assert ext.point_in_geometry(lat=20.5, lon=20.5, geometry=two)
    assert not ext.point_in_geometry(lat=10, lon=10, geometry=two)


def test_cyclone_footprint_replaces_the_radius():
    weeks = pd.DatetimeIndex(["2021-01-04"])
    far_point = pd.DataFrame([gdacs_event("TC", lat=20.0, lon=20.0, eventid=7)])  # ~3,100 km away
    near_point = pd.DataFrame([gdacs_event("TC", lat=0.5, lon=0.5, eventid=8)])  # ~80 km away
    covers_site = {"7": {"type": "Polygon", "coordinates": [square(-1, -1, 25)]}}
    misses_site = {"8": {"type": "Polygon", "coordinates": [square(5, 5, 3)]}}
    # The footprint decides, wherever the GDACS point is...
    assert ext.hazard_weeks(far_point, 0.0, 0.0, weeks, covers_site).tolist() == [True]
    assert ext.hazard_weeks(near_point, 0.0, 0.0, weeks, misses_site).tolist() == [False]
    # ...and a cyclone without a footprint falls back to the radius rule.
    assert ext.hazard_weeks(near_point, 0.0, 0.0, weeks, {}).tolist() == [True]
    assert ext.hazard_weeks(far_point, 0.0, 0.0, weeks, {}).tolist() == [False]


# --- FDA Import Alert 66-40: parsing and the regulatory rule ----------------------------------------
def firms(*rows):
    """(iso3, date_published) pairs as a firm table."""
    return pd.DataFrame([{"firm": f"Firm {i}", "iso3": c, "date_published": d} for i, (c, d) in enumerate(rows)])


def test_parse_import_alert_reads_both_page_layouts():
    page = (net.ROOT / "tests" / "fixtures" / "fda_import_alert_sample.html").read_text(encoding="utf-8")
    parsed = ext.parse_import_alert(page)
    assert parsed["firm"].tolist() == ["Example Pharma (Shanghai) Co., Ltd.", "Sample Labs & Co.",
                                       "Old Layout Chemicals", "Old Layout API Works"]
    assert parsed["iso3"].tolist() == ["CHN", "IND", "", "IND"]  # Canada is not a supplier country
    assert parsed["city"].tolist() == ["Shanghai", "Hyderabad", "Toronto", "Mumbai"]
    assert parsed["region_country"].iloc[1] == "Telangana INDIA"
    assert parsed["date_published"].tolist() == ["2024-03-15", "2023-11-02", "2021-07-01", "2021-01-20"]


def test_listings_count_the_window_before_each_week():
    table = firms(("CHN", "2021-01-04"), ("CHN", "2020-01-05"), ("CHN", "2020-01-04"), ("IND", "2021-01-01"))
    weeks = pd.DatetimeIndex(["2021-01-03", "2021-01-04"])
    # The window is (week - 365 days, week]. Week 2021-01-03 counts 2020-01-05 (364 days back) but
    # not 2020-01-04 (365 days back); week 2021-01-04 counts the firm listed that day and drops 2020-01-05.
    assert ext.listings_in_window(table, "CHN", weeks).tolist() == [1, 1]
    assert ext.listings_in_window(table, "IND", weeks).tolist() == [1, 1]
    assert ext.listings_in_window(table, "POL", weeks).tolist() == [0, 0]


def test_regulatory_states_use_the_count_cutoffs():
    low_cut, high_cut = ext.FDA_COUNT_CUTOFFS
    week = pd.DatetimeIndex(["2022-06-06"])
    table = firms(*[("CHN", "2022-05-01")] * high_cut, *[("IND", "2022-05-01")] * low_cut,
                  *[("USA", "2022-05-01")] * (low_cut - 1))
    states = ext.regulatory_states(table, week)
    assert states["SUP_INT"].tolist() == ["high"]
    assert states["SUP_API_A"].tolist() == ["medium"]
    assert states["SUP_EXC"].tolist() == ["low"]  # no listings
    assert states["SUP_PKG"].tolist() == ["low"]  # just under the first cutoff


def test_missing_cache_gives_a_clear_message(tmp_path):
    with pytest.raises(ext.MissingCacheError, match="fetch_external.py"):
        ext.load_caches(tmp_path / "gpr_monthly.csv", tmp_path / "gdacs_events.csv", tmp_path / "fp.json")


def test_footprints_are_optional(tmp_path):
    (tmp_path / "gpr.csv").write_text("month\n", encoding="utf-8")
    (tmp_path / "gdacs.csv").write_text("eventtype\n", encoding="utf-8")
    paths = (tmp_path / "gpr.csv", tmp_path / "gdacs.csv", tmp_path / "fp.json")
    assert ext.load_caches(*paths, use_footprints=False)[2] == {}
    with pytest.raises(ext.MissingCacheError):
        ext.load_caches(*paths, use_footprints=True)


# --- The committed caches and the generated data ---------------------------------------------------
@pytest.fixture(scope="module")
def caches():
    return ext.load_caches()


def test_caches_cover_the_history_and_match_sources(caches):
    gpr, gdacs, footprints = caches
    assert list(gpr.columns) == ["month", *ext.GPR_COLUMNS]
    ext.monthly_to_weekly(gpr.set_index(pd.to_datetime(gpr["month"]))["GPRC_CHN"], HISTORY)  # no gaps
    assert pd.to_datetime(gpr["month"]).min() <= pd.Timestamp(ext.GPR_BASELINE[0])
    assert set(gdacs["eventtype"]) <= set(ext.GDACS_EVENT_TYPES)
    assert set(gdacs["alertlevel"]) <= set(ext.GDACS_ALERT_LEVELS)
    assert (gdacs["todate"] >= gdacs["fromdate"]).all()
    sources = json.loads(ext.SOURCES_FILE.read_text(encoding="utf-8"))
    assert sources["gpr_monthly.csv"]["rows"] == len(gpr)
    assert sources["gdacs_events.csv"]["rows"] == len(gdacs)
    assert "Caldara" in sources["gpr_monthly.csv"]["citation"]


def test_fda_cache_covers_the_history_and_matches_sources():
    fda = ext.load_fda_cache()
    assert list(fda.columns) == ["firm", "city", "region_country", "iso3", "date_published", "first_seen",
                                 "last_seen", "on_current_list"]
    assert set(fda["iso3"]) <= set(ext.FDA_COUNTRY.values()) | {""}
    window_start = HISTORY[0] - pd.Timedelta(days=ext.FDA_WINDOW_DAYS)
    assert pd.to_datetime(fda["first_seen"]).min() <= window_start  # snapshots reach back far enough
    assert (fda["first_seen"] <= fda["last_seen"]).all()
    assert (~fda["on_current_list"]).any()  # the archive adds firms removed since
    sources = json.loads(ext.SOURCES_FILE.read_text(encoding="utf-8"))["fda_import_alert_66_40.csv"]
    assert sources["rows"] == len(fda)
    assert sources["rows_on_current_list"] == int(fda["on_current_list"].sum())
    assert "66-40" in sources["citation"]


def test_supplier_weekly_roots_equal_the_public_data(caches, supplier_weekly):
    gpr, gdacs, footprints = caches
    geo, hazard = ext.gpr_states(gpr, HISTORY), ext.hazard_states(gdacs, HISTORY, footprints)
    for sup, g in supplier_weekly.sort_values("week").groupby("supplier_id"):
        assert g["geopolitical_risk"].tolist() == geo[sup].tolist(), sup
        assert g["natural_hazard"].tolist() == hazard[sup].tolist(), sup
    reg = ext.regulatory_states(ext.load_fda_cache(), HISTORY)
    for sup, g in supplier_weekly.sort_values("week").groupby("supplier_id"):
        assert g["regulatory_risk"].tolist() == reg[sup].tolist(), sup
    assert set(reg["SUP_PKG"]) == {"low"}  # US: import alerts target foreign firms


def test_ground_truth_records_the_observed_roots(ground_truth):
    roots = ground_truth["observed_roots"]
    assert roots["geopolitical_risk"]["source_file"] == "data/raw/gpr_monthly.csv"
    assert roots["natural_hazard"]["source_file"] == "data/raw/gdacs_events.csv"
    assert roots["regulatory_risk"]["source_file"] == "data/raw/fda_import_alert_66_40.csv"
    assert roots["regulatory_risk"]["count_cutoffs_low_medium_high"] == list(ext.FDA_COUNT_CUTOFFS)
    assert "geopolitical_risk" not in ground_truth["cpts_p_yes"]


def test_generator_ignores_data_after_the_history_window(caches, tmp_path, monkeypatch):
    """The caches run into 2026 for a later backtest; cutting them at the end of history must
    not change the generated dataset."""
    from tests.test_data import load_generator

    gpr, gdacs, footprints = caches
    end = (HISTORY[-1] + pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    cut_events = gdacs[gdacs["fromdate"] <= end]
    cut_footprints = {k: v for k, v in footprints.items() if int(k) in set(cut_events["eventid"])}
    cut = (gpr[gpr["month"] <= end], cut_events, cut_footprints)
    fda = ext.load_fda_cache()
    cut_fda = fda[fda["date_published"] <= end]
    generator = load_generator()
    monkeypatch.setattr(generator.ext, "load_caches", lambda: cut)
    monkeypatch.setattr(generator.ext, "load_fda_cache", lambda: cut_fda)
    generator.generate(out_dir=tmp_path)
    for name in ["supplier_weekly.csv", "disruption_events.csv"]:
        assert (tmp_path / name).read_bytes() == (net.DATA_DIR / name).read_bytes(), name


# --- Fixture file and coverage ------------------------------------------------------------------
FIXTURES = net.ROOT / "tests" / "fixtures"


def test_hazard_rule_on_the_fixture_file():
    """Shanghai (SUP_INT): only the nearby Red cyclone counts; the far flood, the Green
    earthquake, the drought and the Chilean earthquake are all ignored."""
    events = pd.read_csv(FIXTURES / "gdacs_sample.csv")
    _, lat, lon = net.NODE_LOCATIONS["SUP_INT"]
    weeks = pd.date_range("2021-07-12", periods=6, freq="7D")  # 12 Jul .. 16 Aug 2021
    assert ext.hazard_weeks(events, lat, lon, weeks).tolist() == [False, True, True, False, False, False]


def test_driver_columns_cover_every_supplier_week(supplier_weekly):
    for col in ["geopolitical_risk", "natural_hazard", "regulatory_risk"]:
        assert supplier_weekly[col].notna().all(), col
        assert set(supplier_weekly[col]) <= set(net.BN_STATES[col]), col
    counts = supplier_weekly.groupby("supplier_id")["week"].agg(["count", "nunique", "min", "max"])
    assert set(counts.index) == set(net.SUPPLIERS)
    assert (counts["count"] == net.N_WEEKS).all() and (counts["nunique"] == net.N_WEEKS).all()
    assert (counts["min"] == 0).all() and (counts["max"] == net.N_WEEKS - 1).all()
