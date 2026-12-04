import json

import pytest

from risk import data
from risk import network as net


@pytest.fixture(scope="session")
def tables():
    return data.load_tables()


@pytest.fixture(scope="session")
def supplier_weekly(tables):
    return tables["supplier_weekly"]


@pytest.fixture(scope="session")
def ground_truth():
    with open(net.DATA_DIR / "ground_truth.json", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def fitted(supplier_weekly):
    from risk import bayes_net as bn

    return bn.fit(supplier_weekly)


@pytest.fixture(scope="session")
def handoff(fitted, supplier_weekly):
    from risk import bayes_net as bn

    return bn.handoff(fitted[0], supplier_weekly, net.HORIZON_START)


@pytest.fixture(scope="session")
def mc_inputs(tables, handoff):
    from risk import monte_carlo as mc

    return mc.build_inputs(tables, *handoff)
