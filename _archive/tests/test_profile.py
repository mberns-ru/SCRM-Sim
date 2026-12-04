import pytest

from risk import network as net
from risk import profile


@pytest.mark.parametrize("sup", net.SUPPLIERS)
def test_episodes_match_events(tables, sup):
    ev = profile.episodes(tables["disruption_events"], sup)
    assert len(ev) == (tables["disruption_events"]["node_id"] == sup).sum()
    assert (ev["end"] > ev["start"]).all()
    assert profile.episode_stats(tables["disruption_events"], sup)["count"] == len(ev)


@pytest.mark.parametrize("sup", net.SUPPLIERS)
def test_audit_history_is_quarterly(supplier_weekly, sup):
    hist = profile.audit_history(supplier_weekly, sup)
    assert len(hist) == 20
    assert set(hist["audit"]) <= set(net.BN_STATES["quality_audit"])


@pytest.mark.parametrize("sup", net.SUPPLIERS)
def test_rejections_and_otif(tables, sup):
    rej = profile.rejections_by_quarter(tables["shipments"], sup)
    assert len(rej) == 20 and (rej["rejected_lots"] >= 0).all()
    assert 0 <= profile.otif(tables["shipments"], sup) <= 1


def test_facts_for_china_intermediate(tables, supplier_weekly):
    facts = profile.supplier_facts(tables["nodes"], tables["lanes"], supplier_weekly, "SUP_INT")
    assert facts["Region"] == "China"
    assert facts["Single source today"] == "yes"
    assert facts["In visibility program"] == "no"
    backup = profile.supplier_facts(tables["nodes"], tables["lanes"], supplier_weekly, "SUP_INT_B")
    assert backup["Used for Product X today"].startswith("no")
