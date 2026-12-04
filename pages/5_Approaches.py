import pandas as pd
import streamlit as st

import ui
from risk import network as net

# Mitigation scenarios the Monte Carlo compares (Wang & Jie, 2019: flexibility, redundancy, visibility;
# Schmitt & Singh, 2009: backup recovery and inventory sweeps).
SCENARIOS = [
    ("Baseline", "Current network: single-source intermediate from China, 4 weeks finished-goods safety stock."),
    ("Dual-source intermediate", "Qualify the EU backup and order 30% of the intermediate from it. During a "
     "disruption the backup does not switch on instantly: it starts after a delay, ramps up to partial "
     "capacity and then to full capacity (Schmitt & Singh, 2009)."),
    ("Safety-stock sweep", "Hold 2, 3, ... 8 weeks of finished goods, giving a curve of risk reduced "
     "against inventory held instead of a single point."),
    ("Visibility for all suppliers", "Every supplier shares inventory and forecast data, so disruptions are "
     "spotted and worked around sooner."),
]

# Our BN risk drivers placed in the two risk taxonomies from the literature.
TAXONOMY = pd.DataFrame(
    [list(v) for v in net.RISK_TAXONOMY.values()],
    columns=["Data source", "Jaberidoost et al. (2013)", "Wang & Jie (2019)"],
    index=[net.BN_LABELS[k] for k in net.RISK_TAXONOMY],
)

PIPELINE = """
flowchart LR
    data[("Five years of history<br/>supplier risk, events,<br/>shipments, demand")]
    bn["`Bayesian network
*why* disruptions happen`"]
    hand["Weekly disruption and<br/>lot-rejection probabilities<br/>per supplier, next 52 weeks"]
    mc["`Monte Carlo simulation
*how much* is at risk`"]
    dec["Mitigation decision<br/>dual source, safety stock,<br/>visibility"]
    data --> bn
    data -- "lead times, durations,<br/>demand, inventory policy" --> mc
    bn --> hand --> mc --> dec
"""

BN_DIAGRAM = """
flowchart LR
    subgraph IN["Inputs"]
        direction TB
        i1["supplier_weekly.csv<br/>1,300 supplier-weeks"]
        i2["Network structure<br/>from domain knowledge"]
        i3["Evidence you set<br/>e.g. geopolitical risk = high"]
    end
    subgraph M["Bayesian network"]
        direction TB
        m1["Risk drivers<br/>geopolitical, hazard, regulatory,<br/>financial, audit, utilization"]
        m2["Events<br/>disruption, quality failure"]
        m3["Consequences<br/>late delivery, shortage"]
        m1 --> m2 --> m3
    end
    subgraph OUT["Outputs"]
        direction TB
        o1["What-if probabilities<br/>of each event"]
        o2["Diagnosis<br/>likely causes of a shortage"]
        o3["Hand-off to Monte Carlo<br/>weekly P(disruption) per supplier"]
    end
    IN --> M --> OUT
"""

MC_DIAGRAM = """
flowchart LR
    subgraph IN["Inputs"]
        direction TB
        i1["From the Bayesian network<br/>weekly P(disruption), P(lot rejected)"]
        i2["Fitted from history<br/>lead times, disruption lengths,<br/>demand trend and season"]
        i6["Backup recovery<br/>start delay, ramp-up,<br/>partial capacity"]
        i3["Network and policy<br/>capacities, safety stock"]
        i4["Scenario<br/>e.g. dual source the intermediate"]
    end
    subgraph M["Monte Carlo simulation"]
        direction TB
        m1["Draw one possible year<br/>disruptions, lead times, demand"]
        m2["Play the network<br/>week by week for 52 weeks"]
        m3["Repeat 5,000 times"]
        m1 --> m2 --> m3
    end
    subgraph OUT["Outputs"]
        direction TB
        o1["Service<br/>fill-rate distribution,<br/>worst week, P(stockout)"]
        o2["Impact<br/>patient-weeks lost,<br/>revenue at risk (VaR, CVaR)"]
        o3["Scenario comparison<br/>risk reduced vs. inventory held"]
    end
    IN --> M --> OUT
"""

COMPARISON = pd.DataFrame(
    {
        "Bayesian network": [
            "Why are suppliers disrupted, and how likely is it?",
            "Risk identification and assessment",
            "Probabilities of events and their causes",
            "Explains cause and effect; reasons forward (what-if) and backward (diagnosis); "
            "each link can be read on its own",
            "Weekly snapshots, no inventory or time dynamics; needs the network structure up front",
        ],
        "Monte Carlo simulation": [
            "How much supply and revenue is at risk, and which mitigation helps most?",
            "Risk modelling and mitigation",
            "Distributions of service level, shortages and losses",
            "Captures inventory buffers, lead times and timing; gives the full range of "
            "outcomes, including bad years",
            "Only as good as its input probabilities, which it borrows from the network",
        ],
    },
    index=["Question", "Step in the risk cycle", "Answer is a...", "Strength", "Limitation"],
)

ui.page_header(
    "Methods",
    f"The data shows where supply broke in the past. Two models work together to turn that into a forecast "
    f"and a decision for {net.PRODUCT}. The **Bayesian network** "
    "explains *why* suppliers get disrupted and how likely that is. The **Monte Carlo simulation** "
    "turns those probabilities into *how much* supply, patient therapy and revenue are at risk, "
    "and tests which mitigation reduces that risk most.",
)

# --- How they fit together ----------------------------------------------------
with ui.section("Overview", "How the models fit together", icon=":material/route:"):
    st.mermaid_chart(
        PIPELINE,
        alt="History feeds the Bayesian network, whose weekly disruption probabilities feed "
        "the Monte Carlo simulation, which compares mitigations to inform a decision",
    )
    st.caption(
        "Vishnu et al. (2019) describe supply chain risk management as identify, assess, model, "
        "mitigate and monitor. The Bayesian network covers identifying and assessing risk; the "
        "Monte Carlo covers modelling its impact and comparing mitigations."
    )

    st.table(COMPARISON, alt="Side-by-side comparison of the Bayesian network and the Monte Carlo simulation")

# --- Bayesian network -----------------------------------------------------------
with ui.section("Model 1 · Why", "Bayesian network", icon=":material/hub:"):
    st.markdown(
        """
**Purpose:** estimate how likely each supplier is to be disrupted, and trace how risks cascade
into shortages.

A Bayesian network is a map of cause and effect with a probability on every link. Risk
drivers from the Wang & Jie (2019) taxonomy feed **events** (a disruption or a rejected lot),
which lead to **consequences** (a late delivery, then a material shortage). Two mitigations,
dual sourcing and supplier visibility, weaken those links. The links come from domain
knowledge, and the probabilities on them are learned from five years of supplier data.

This addresses a gap Vishnu et al. (2019) point out: most risk models treat risks as
independent, when in practice they cascade. Lawrence et al. (2020) use the same kind of model for
pharmaceutical supplier vulnerability to severe weather after Hurricane Maria.

**Risk drivers and where they come from.** Each driver maps onto the pharmaceutical risk
categories in Jaberidoost et al. (2013) and Wang & Jie (2019). Three are real public data; the
rest are simulated from the ground-truth model.
"""
    )
    st.table(TAXONOMY, alt="Each Bayesian network risk driver with its data source and its category in two risk taxonomies")
    st.caption(
        "Regulatory risk is among the most often cited in the review by Jaberidoost et al. (2013). Here it "
        "is the supplier country's regulatory climate: how many of its firms FDA added to Import Alert 66-40 "
        "(drug GMP failures) in the past year. It is separate from the supplier's own quality audit, so the "
        "network can tell a country-wide problem from a site-level one. Import alerts target foreign firms, "
        "so domestic GMP problems would need FDA warning letters."
    )
    st.mermaid_chart(
        BN_DIAGRAM,
        alt="Bayesian network inputs (supplier history, structure, evidence) flow through drivers, "
        "events and consequences to what-if probabilities, diagnosis and the Monte Carlo hand-off",
    )
    st.markdown(
        """
**What it answers** (the analyses follow Lawrence et al., 2020)
- **Forward, or prognostic, reasoning:** *what if* a supplier's country becomes unstable? Setting
  evidence on a driver updates the chance of every downstream event.
- **Backward, or diagnostic, reasoning:** *what caused* a disruption or shortage? Observing the
  outcome updates the probability of each driver, ranking the likely causes.
- **Base and pessimistic scenarios:** current conditions against stressed ones, for example
  geopolitical risk held high for the China intermediate supplier.
- **Sensitivity (tornado chart):** how far P(disruption) moves as each driver swings from its best
  to its worst state, showing which drivers matter most.
- *How likely* is each supplier to be disrupted in each week of the coming year? This is the hand-off to the Monte Carlo.
"""
    )

# --- Monte Carlo ----------------------------------------------------------------
with ui.section("Model 2 · How much", "Monte Carlo simulation", icon=":material/casino:"):
    st.markdown(
        f"""
**Purpose:** quantify how much supply is at risk over the next 52 weeks, and compare mitigations
on equal terms.

A Monte Carlo simulation plays out thousands of possible futures. In each one, suppliers are
disrupted at random (using the Bayesian network's probabilities), shipments take longer or
shorter, lots get rejected and demand moves up and down. Inventory flows through the network
week by week, and any demand that cannot be met is a shortage. Looking across all the runs
shows not just the average year but also how bad a bad year gets.

Following Schmitt & Singh (2009), the simulation goes beyond supplier outages:

- **Risk profile per supplier:** each supplier has its own weekly disruption probability (from
  the Bayesian network) and a lognormal duration by cause (from the history). Transport-lane and
  port disruptions are not modelled yet: the history has none, so they would be pure assumptions.
- **Backup recovery:** a backup source needs time to start, then ramps up through partial capacity
  to full capacity, so dual sourcing is not modelled as an instant switch.
- **What happens to unmet demand:** a share of patients waits (a backorder, filled late) and the
  rest is lost (therapy missed, counted as patient-weeks lost).
- **Risk depends on timing:** the same outage costs little when stock is high and a lot when it is
  low, so the simulation tracks inventory week by week instead of scoring risk once.

Every scenario uses the same random draws, so differences between scenarios come from the
mitigation, not from luck. The {len(SCENARIOS)} scenarios are:
"""
        + "\n".join(f"- **{name}:** {desc}" for name, desc in SCENARIOS)
    )
    st.mermaid_chart(
        MC_DIAGRAM,
        alt="Monte Carlo inputs (network probabilities, fitted history, policy, scenario) are "
        "simulated week by week 5,000 times to give service, impact and scenario comparisons",
    )
    st.markdown(
        """
**What it answers**
- How often will patients go without supply? The full distribution of fill rate (the share of
  demand served on time), the share of weeks below 95% and 99%, the worst single week, and the
  chance of a stockout.
- How much is at stake: patient-weeks of therapy lost, and revenue at risk in a typical and a bad
  year (value at risk, VaR, and the average beyond it, CVaR)?
- Which mitigation buys the most risk reduction for the inventory it ties up?
- **Stress test:** if the China intermediate supplier is down for 6 weeks, how long until patients
  feel it (time to impact), and how long until service is back to normal (time to recover)?
"""
    )

# --- Validation ---------------------------------------------------------------
with ui.section("Validation", "How the models are checked", icon=":material/verified:"):
    st.markdown(
        """
The data is synthetic, generated from a known ground-truth model, so each method can be checked
against the right answer:

- **Bayesian network:** compare the learned probabilities to the true ones in `ground_truth.json`.
  Where there is enough data they should match within a few percentage points. Hold out the last
  year of history and score the weekly disruption forecasts with the Brier score (mean squared
  error of a probability) and a calibration plot (predicted against observed rates by supplier).
- **Monte Carlo:** fitted lead times and demand should match the true values. With disruptions
  switched off, the network should serve 100% of demand and average inventory should match the
  value the inventory policy implies (the check Schmitt & Singh, 2009, use for their base model).
  Each mitigation should improve service, more disruption should make it worse, and results should
  stop changing as the number of runs grows.
- An automated test suite (`pytest`) reruns these checks after every change, and each model page
  shows them live.
"""
    )

ui.takeaway(
    "The Bayesian network answers question 1 (who is likely to be disrupted, and why). Its weekly "
    "probabilities feed the Monte Carlo, which answers questions 2 and 3 (how much supply is at risk, and "
    "which mitigation helps most). The next two pages show both models built on the data, with their "
    "validation.",
    title="Summary",
)
with st.container(horizontal=True):
    st.page_link("pages/6_Bayesian_Network.py", label="Bayesian network", icon=":material/hub:")
    st.page_link("pages/7_Monte_Carlo.py", label="Monte Carlo simulation", icon=":material/casino:")

ui.up_next("pages/5_Approaches.py")
ui.data_sources_footer()
