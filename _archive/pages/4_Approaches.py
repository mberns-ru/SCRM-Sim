import pandas as pd
import streamlit as st

import ui
from risk import monte_carlo as mc
from risk import network as net

PIPELINE = """
flowchart LR
    data[("Five years of history<br/>supplier risk, events,<br/>shipments, demand")]
    bn["Bayesian network<br/><i>why</i> disruptions happen"]
    hand["Weekly disruption and<br/>lot-rejection probabilities<br/>per supplier, next 52 weeks"]
    mc["Monte Carlo simulation<br/><i>how much</i> is at risk"]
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
        m1["Risk drivers<br/>geopolitical, hazard, financial,<br/>audit, utilization"]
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
        o1["Service<br/>fill rate, P(stockout)"]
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
    "Approaches",
    f"Two models work together to answer the problem for {net.PRODUCT}. The **Bayesian network** "
    "explains *why* suppliers get disrupted and how likely that is. The **Monte Carlo simulation** "
    "turns those probabilities into *how much* supply, patient therapy and revenue are at risk, "
    "and tests which mitigation reduces that risk most."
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
independent, when in practice they cascade.
"""
    )
    st.mermaid_chart(
        BN_DIAGRAM,
        alt="Bayesian network inputs (supplier history, structure, evidence) flow through drivers, "
        "events and consequences to what-if probabilities, diagnosis and the Monte Carlo hand-off",
    )
    st.markdown(
        """
**What it answers**
- *What if* a supplier's region becomes unstable? The network updates the chance of every downstream event.
- *What caused* a shortage? Working backward, it ranks which drivers are most over-represented.
- *How likely* is each supplier to be disrupted in each week of the coming year? This is the hand-off to the Monte Carlo.
"""
    )
    st.page_link("pages/6_Bayesian_Network.py", label="Open the Bayesian network", icon=":material/arrow_forward:")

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

Every scenario uses the same random draws, so differences between scenarios come from the
mitigation, not from luck. The {len(mc.SCENARIOS)} scenarios are:
"""
        + "\n".join(f"- **{sc.name}:** {sc.description}" for sc in mc.SCENARIOS)
    )
    st.mermaid_chart(
        MC_DIAGRAM,
        alt="Monte Carlo inputs (network probabilities, fitted history, policy, scenario) are "
        "simulated week by week 5,000 times to give service, impact and scenario comparisons",
    )
    st.markdown(
        """
**What it answers**
- How often will patients go without supply (fill rate, chance of a stockout)?
- How much is at stake: patient-weeks of therapy lost, and revenue at risk in a typical and a bad year (value at risk)?
- Which mitigation buys the most risk reduction for the inventory it ties up?
"""
    )
    st.page_link("pages/5_Monte_Carlo.py", label="Open the Monte Carlo simulation", icon=":material/arrow_forward:")

# --- Validation ---------------------------------------------------------------
with ui.section("Validation", "How we know the models work", icon=":material/verified:"):
    st.markdown(
        """
The data is synthetic, generated from a known ground-truth model, so each method can be checked
against the right answer:

- **Bayesian network:** the learned probabilities are compared to the true ones. Where there
  is enough data they match within a few percentage points.
- **Monte Carlo:** fitted lead times and demand match the true values within 10% and 5%. With
  disruptions switched off, the network serves 100% of demand. Each mitigation improves service,
  and more disruption makes it worse.
- An automated test suite (`pytest`) reruns these checks after every change.
"""
    )

ui.data_sources_footer()
