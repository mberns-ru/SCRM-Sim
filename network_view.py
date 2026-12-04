"""The supply network as a Graphviz diagram or a D3 SVG world map, with a Map / Graph switch.

Used by the Problem page (static network) and the Data page (network in a chosen week,
with disrupted suppliers highlighted).
"""

from pathlib import Path

import streamlit as st

from risk import network as net

# Same color code in the graph and the map.
TIER_FILL = {"supplier": "#dbeafe", "manufacturing": "#fde68a", "distribution": "#bbf7d0"}
OUTLINE = "#64748b"
SINGLE_SOURCE = "#b91c1c"
DISRUPTED = "#D46A3C"

# Which side of its marker each map label sits on, so neighbouring labels don't collide.
LABEL_SIDE = {"MFG_API": "left", "SUP_INT_B": "below", "SUP_EXC": "right", "DC_EU": "above",
              "SUP_PKG": "above", "DC_USE": "right", "MFG_DP": "right", "MFG_PKG": "below", "DC_USW": "right",
              "SUP_INT": "left", "SUP_API_A": "above"}

LEGEND = (
    "Blue: suppliers. Yellow: manufacturing. Green: distribution. Red outline: single source today. "
)


# The map is a Streamlit custom component (v2): D3 draws the base map, lanes and nodes in an SVG.
# It redraws in place when `data` changes, so scrubbing weeks on the Data page doesn't reload it.
_ASSETS = Path(__file__).parent / "assets"
_VENDOR = _ASSETS / "vendor"  # D3, topojson-client and the world outline, so the map works offline


def _vendored(var: str, filename: str) -> str:
    """A UMD library as a local object: called with its own `exports`/`module`, it fills `var`
    instead of defining a global on the app page."""
    src = (_VENDOR / filename).read_text(encoding="utf-8")
    return f"const {var} = {{}};\n(function (exports, module) {{\n{src}\n}}).call({var}, {var}, {{}});\n"


def _map_js() -> str:
    world = (_VENDOR / "countries-110m.json").read_text(encoding="utf-8")
    return (
        _vendored("VENDOR_D3", "d3.min.js")
        + _vendored("VENDOR_TOPOJSON", "topojson-client.min.js")
        + f"const VENDOR_WORLD = {world};\n"
        + (_ASSETS / "network_map.js").read_text(encoding="utf-8")
    )


_NETWORK_MAP = st.components.v2.component(
    "supply_network_map",
    html='<div class="netmap"></div>',
    css=(_ASSETS / "network_map.css").read_text(encoding="utf-8"),
    js=_map_js(),
)
MAP_ALT = (
    "World map of the supply network: suppliers in India and China ship by ocean to the API site in "
    "Ireland, which feeds US drug product and packaging sites and distribution centers in the US and EU; "
    "an EU backup supplier is not yet used."
)


def network_dot(disrupted: dict[str, str] | None = None) -> str:
    """Graphviz source. `disrupted` maps node_id to a short note, e.g. 'geopolitical, week 2 of 5'."""
    disrupted = disrupted or {}
    lines = [
        "digraph G {",
        '  rankdir=LR; bgcolor="transparent"; nodesep=0.15; ranksep=0.45;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, margin="0.12,0.05", '
        f'color="{OUTLINE}", fontcolor="#0f172a"];',
        f'  edge [color="{OUTLINE}", fontname="Helvetica", fontsize=11, fontcolor="{OUTLINE}"];',
    ]
    for node_id, role, tier, region, _cap, single, active in net.NODES:
        extra = ""
        if single:
            extra = f', color="{SINGLE_SOURCE}", penwidth=2'
        if not active:
            extra = ', style="rounded,filled,dashed"'
        label = f"<B>{node_id}</B><BR/>{role}<BR/>{region}"
        if node_id in disrupted:
            label += f'<BR/><FONT COLOR="{DISRUPTED}"><B>Disrupted: {disrupted[node_id]}</B></FONT>'
        lines.append(f'  {node_id} [label=<{label}>, fillcolor="{TIER_FILL[tier]}"{extra}];')
    for src, dst, mode, lt, _sd in net.LANES:
        style = ', style="dashed"' if src == "SUP_INT_B" else ""
        if src in disrupted:
            style += f', color="{DISRUPTED}", penwidth=2'
        lines.append(f'  {src} -> {dst} [label="{mode}, {lt:g} wk"{style}];')
    lines.append("}")
    return "\n".join(lines)


# Trouble scale for the simulator map: gray (no trouble) -> amber -> red as the chance a node is in
# trouble that week rises. Stops are (chance, color); colors between stops are blended.
TROUBLE_STOPS = [(0.0, "#94A3B8"), (0.25, "#E3A13B"), (0.6, "#B91C1C")]


def trouble_color(p: float) -> str:
    """Hex color for a chance of trouble on TROUBLE_STOPS."""
    p = min(max(float(p), 0.0), 1.0)
    for (p0, c0), (p1, c1) in zip(TROUBLE_STOPS, TROUBLE_STOPS[1:]):
        if p <= p1:
            w = (p - p0) / (p1 - p0)
            break
    else:
        (p0, c0), (p1, c1), w = TROUBLE_STOPS[-2], TROUBLE_STOPS[-1], 1.0
    a, b = rgba(c0), rgba(c1)
    return "#" + "".join(f"{round(x + (y - x) * w):02X}" for x, y in zip(a[:3], b[:3]))


def rgba(hex_color: str) -> list[int]:
    return [int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]


def network_map_data(
    disrupted: dict[str, str] | None = None,
    height: int = 480,
    trouble: dict[str, float] | None = None,
    trouble_notes: dict[str, str] | None = None,
    backup_active: bool = False,
) -> dict:
    """What the map component draws: nodes (location, color, label side, halo, tooltip) and lanes.

    `disrupted` (Data page) marks suppliers down this week with a full orange halo. `trouble` (simulator)
    gives each node a chance of being in trouble this week, shown as the halo's size and color and as the
    color of the lanes it ships on; `trouble_notes` adds a line per node to its tooltip. `backup_active`
    shows the EU backup supplier as in use (dual sourcing applied)."""
    disrupted = disrupted or {}
    trouble_notes = trouble_notes or {}
    nodes = []
    for node_id, role, tier, region, cap, single, active in net.NODES:
        place, lat, lon = net.NODE_LOCATIONS[node_id]
        active = active or (backup_active and node_id == "SUP_INT_B")
        single = single and not (backup_active and node_id == "SUP_INT")
        notes = ["single source"] if single else []
        if not active:
            notes.append("qualified backup, not used for Product X yet")
        elif backup_active and node_id in ("SUP_INT", "SUP_INT_B"):
            notes.append("dual sourced: SUP_INT 70%, SUP_INT_B 30%")
        if node_id in disrupted:
            notes.append(f"disrupted: {disrupted[node_id]}")
        if node_id in trouble_notes:
            notes.append(trouble_notes[node_id])
        if trouble is not None:
            halo, halo_color = float(trouble.get(node_id, 0.0)), trouble_color(trouble.get(node_id, 0.0))
        else:
            halo, halo_color = (1.0 if node_id in disrupted else 0.0), DISRUPTED
        nodes.append(
            {
                "id": node_id,
                "lonlat": [lon, lat],
                "fill": TIER_FILL[tier],
                "single": bool(single),
                "active": bool(active),
                "halo": halo,
                "halo_color": halo_color,
                "side": LABEL_SIDE.get(node_id, "above"),
                "tip": f"{node_id}\n{role}\n{place} ({region})"
                + (f"\nCapacity {cap:,} packs/week" if cap else "")
                + "".join(f"\n{n[0].upper()}{n[1:]}" for n in notes),
            }
        )
    lanes = []
    for src, dst, mode, lt, sd in net.LANES:
        backup = src == "SUP_INT_B" and not backup_active
        if trouble is not None:
            p = float(trouble.get(src, 0.0))
            color = trouble_color(p) + ("66" if backup else "DD")
            width = 1.75 + 2.0 * p
        else:
            color = DISRUPTED if src in disrupted else OUTLINE + ("66" if backup else "CC")
            width = 2.5 if src in disrupted else 1.75
        lanes.append(
            {
                "src": src,
                "dst": dst,
                "color": color,
                "width": width,
                "dashed": backup,
                "tip": f"{src} → {dst}\n{mode}, {lt:g} weeks planned (sd {sd:g})"
                + ("\nBackup lane, not used yet" if backup else "")
                + ("\nNot shipping: supplier disrupted" if src in disrupted else "")
                + (f"\nSource in trouble this week: {trouble.get(src, 0.0):.0%} of runs" if trouble is not None else ""),
            }
        )
    return {"height": height, "nodes": nodes, "lanes": lanes, "alt": MAP_ALT}


def trouble_map(key: str, trouble: dict[str, float], trouble_notes: dict[str, str], backup_active: bool,
                height: int = 480) -> None:
    """The network map coloured by each node's chance of trouble in one week (simulator page)."""
    _NETWORK_MAP(data=network_map_data(None, height, trouble, trouble_notes, backup_active), key=key)


def show_network(
    key: str, disrupted: dict[str, str] | None = None, height: int = 480, default: str = "Map"
) -> None:
    """Map / Graph switch (starting on `default`), the chosen view, and a caption with the color code."""
    view = st.segmented_control(
        "View",
        ["Map", "Graph"],
        default=default,
        required=True,
        format_func=lambda v: {"Map": ":material/public: Map", "Graph": ":material/account_tree: Graph"}[v],
        key=key,
        label_visibility="collapsed",
    )
    note = "Orange: disrupted this week. " if disrupted else ""
    if view == "Map":
        _NETWORK_MAP(data=network_map_data(disrupted, height), key=f"{key}_map")
        st.caption(
            LEGEND + note + "Faded, dashed: the qualified EU backup for the key intermediate, not yet used for "
            f"{net.PRODUCT}. Arrows show the direction of flow. Hover a node or lane for details; drag to pan, "
            "scroll to zoom, double-click to reset. "
            "Locations are illustrative: the sites are fictional."
        )
    else:
        st.graphviz_chart(
            network_dot(disrupted),
            width="stretch",
            alt="Supply network: four suppliers feed the API, drug product and packaging sites, "
            "which ship to three distribution centers; an EU backup supplier is not yet used.",
        )
        st.caption(
            LEGEND + note + "Dashed: the qualified EU backup for the key intermediate, not yet used "
            f"for {net.PRODUCT}. Everything is counted in finished-pack equivalents."
        )
