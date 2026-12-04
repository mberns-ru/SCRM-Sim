// Supply network on a D3 SVG world map (Streamlit custom component v2).
// Python passes `data` = { height, nodes, lanes, alt }; see network_view.network_map_data().
// Works offline: network_view.py prepends the vendored libraries from assets/vendor/ to this file,
// defining VENDOR_D3 (D3 v7), VENDOR_TOPOJSON (topojson-client) and VENDOR_WORLD (world-atlas 110m countries).
/* global VENDOR_D3, VENDOR_TOPOJSON, VENDOR_WORLD */

const NODE_R = 8; // marker radius, px
const HALO_R = 17; // halo radius at full strength (halo = 1), px
const LABEL_GAP = 13; // label distance from the marker's center, px
const BEND = 0.2; // lane curvature: control-point offset as a share of the lane's length
const PAD = { top: 56, right: 36, bottom: 36, left: 36 }; // room for labels and the arcs' bulge
const MIN_HEIGHT = 320; // px; the height otherwise follows the network's shape, up to data.height
const ARROW = "M3.5,0 L-3.5,-3.2 L-1.6,0 L-3.5,3.2 Z"; // ~7 px arrowhead pointing along +x

let libs = null; // built once, shared by every instance on the page
function loadLibs() {
  if (!libs) {
    const world = VENDOR_WORLD;
    const countries = world.objects.countries;
    libs = {
      d3: VENDOR_D3,
      land: VENDOR_TOPOJSON.feature(world, countries),
      borders: VENDOR_TOPOJSON.mesh(world, countries, (a, b) => a !== b),
    };
  }
  return libs;
}

const instances = new WeakMap(); // parentElement -> per-instance state (zoom, observer, last data)

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".netmap");
  if (!root) return;

  let state = instances.get(parentElement);
  if (!state) {
    state = { transform: null, observer: null, data: null, libs: null };
    instances.set(parentElement, state);
  }
  state.data = data;

  state.libs = loadLibs();
  draw(root, state);
  if (!state.observer) {
    state.observer = new ResizeObserver(() => draw(root, state));
    state.observer.observe(root);
  }

  return () => {
    state.observer?.disconnect();
    instances.delete(parentElement);
  };
}

function draw(root, state) {
  const { d3, land, borders } = state.libs;
  const { nodes, lanes, alt, height: maxHeight } = state.data;
  const width = root.clientWidth;
  if (!width) return;
  if (state.width !== width) state.transform = null; // a resize resets the zoom
  state.width = width;

  // Fit the nodes, not the whole world, to the width; the height follows (between MIN_HEIGHT and
  // data.height). If the network is too tall for that, fit it to data.height instead.
  const points = { type: "MultiPoint", coordinates: nodes.map((n) => n.lonlat) };
  const projection = d3.geoNaturalEarth1().fitExtent([[PAD.left, PAD.top], [width - PAD.right, 1e5]], points);
  const ys = nodes.map((n) => projection(n.lonlat)[1]);
  const [tx, ty] = projection.translate();
  projection.translate([tx, ty + PAD.top - Math.min(...ys)]); // fitExtent centers vertically: move to the top
  const bottom = Math.max(...ys) - Math.min(...ys) + PAD.top + PAD.bottom;
  let height = Math.max(MIN_HEIGHT, Math.ceil(bottom));
  if (height > maxHeight) {
    height = maxHeight;
    projection.fitExtent([[PAD.left, PAD.top], [width - PAD.right, height - PAD.bottom]], points);
  } else if (height > bottom) {
    const [x, y] = projection.translate();
    projection.translate([x, y + (height - bottom) / 2]); // center a short network within MIN_HEIGHT
  }
  root.style.height = `${height}px`;
  const base = Object.fromEntries(nodes.map((n) => [n.id, projection(n.lonlat)]));

  root.querySelector("svg")?.remove();
  const svg = d3
    .select(root)
    .append("svg")
    .attr("width", width)
    .attr("height", height)
    .attr("role", "img")
    .attr("aria-label", alt);

  // Base map, scaled as a whole by the zoom transform.
  const mapLayer = svg.append("g").attr("class", "land");
  const geo = d3.geoPath(projection);
  mapLayer.append("path").datum(land).attr("class", "country").attr("d", geo);
  mapLayer.append("path").datum(borders).attr("class", "border").attr("d", geo);

  // Lanes, arrowheads, markers and labels are re-placed in screen space on zoom so they keep their size.
  const laneLayer = svg.append("g");
  const lanePaths = laneLayer
    .selectAll("g")
    .data(lanes)
    .join("g")
    .attr("class", (d) => `lane${d.dashed ? " dashed" : ""}`)
    .style("--lane-color", (d) => d.color)
    .style("--lane-width", (d) => `${d.width}px`);
  lanePaths.append("path").attr("class", "lane-line");
  lanePaths.append("path").attr("class", "lane-arrow").attr("d", ARROW);
  lanePaths.append("path").attr("class", "lane-hit");

  const nodeLayer = svg.append("g");
  const markers = nodeLayer
    .selectAll("g")
    .data(nodes)
    .join("g")
    .attr("class", (d) => `node${d.active ? "" : " inactive"}${d.single ? " single" : ""}`);
  // Halo: strength 0..1 sets its size and opacity (a disrupted supplier on the Data page is 1; on the
  // simulator page it is the chance the node is in trouble that week).
  markers
    .filter((d) => d.halo > 0.02)
    .append("circle")
    .attr("class", "halo")
    .attr("r", (d) => NODE_R + 2 + (HALO_R - NODE_R - 2) * Math.sqrt(d.halo))
    .style("fill", (d) => d.halo_color)
    .style("opacity", (d) => 0.2 + 0.35 * d.halo);
  markers.append("circle").attr("class", "marker").attr("r", NODE_R).style("fill", (d) => d.fill);
  markers
    .append("text")
    .attr("class", "label")
    .text((d) => d.id)
    .attr("text-anchor", (d) => ({ left: "end", right: "start" })[d.side] ?? "middle")
    .attr("dominant-baseline", (d) => ({ above: "auto", below: "hanging" })[d.side] ?? "central")
    .attr("x", (d) => ({ left: -LABEL_GAP, right: LABEL_GAP })[d.side] ?? 0)
    .attr("y", (d) => ({ above: -LABEL_GAP, below: LABEL_GAP })[d.side] ?? 0);

  function place(t) {
    mapLayer.attr("transform", t);
    const pos = Object.fromEntries(Object.entries(base).map(([id, p]) => [id, t.apply(p)]));
    markers.attr("transform", (d) => `translate(${pos[d.id]})`);
    lanePaths.each(function (d) {
      const [x0, y0] = pos[d.src];
      const [x1, y1] = pos[d.dst];
      const dx = x1 - x0;
      const dy = y1 - y0;
      const len = Math.hypot(dx, dy) || 1;
      // Bow every lane upward (screen y points down), like a flight path.
      let [nx, ny] = [-dy / len, dx / len];
      if (ny > 0) [nx, ny] = [-nx, -ny];
      const cx = (x0 + x1) / 2 + nx * BEND * len;
      const cy = (y0 + y1) / 2 + ny * BEND * len;
      const curve = `M${x0},${y0} Q${cx},${cy} ${x1},${y1}`;
      const g = d3.select(this);
      g.selectAll(".lane-line, .lane-hit").attr("d", curve);
      // The quadratic's midpoint and its direction there (parallel to the chord).
      const mx = 0.25 * x0 + 0.5 * cx + 0.25 * x1;
      const my = 0.25 * y0 + 0.5 * cy + 0.25 * y1;
      const angle = (Math.atan2(dy, dx) * 180) / Math.PI;
      g.select(".lane-arrow").attr("transform", `translate(${mx},${my}) rotate(${angle})`);
    });
  }

  const zoom = d3
    .zoom()
    .scaleExtent([1, 8])
    .translateExtent([[-width, -height], [2 * width, 2 * height]])
    .on("zoom", (event) => {
      state.transform = event.transform;
      place(event.transform);
    });
  svg.call(zoom).on("dblclick.zoom", () => svg.transition().duration(300).call(zoom.transform, d3.zoomIdentity));
  const start = state.transform ?? d3.zoomIdentity;
  svg.call(zoom.transform, start);
  place(start);

  // Tooltip: one per instance, positioned inside the root.
  let tip = root.querySelector(".netmap-tip");
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "netmap-tip";
    root.appendChild(tip);
  }
  tip.style.opacity = 0;
  const show = (event, d) => {
    tip.textContent = d.tip;
    tip.style.opacity = 1;
    move(event);
  };
  const move = (event) => {
    const [x, y] = d3.pointer(event, root);
    const flip = x > width - 240;
    tip.style.left = `${flip ? x - 14 - tip.offsetWidth : x + 14}px`;
    tip.style.top = `${Math.max(4, Math.min(y + 14, height - tip.offsetHeight - 4))}px`;
  };
  const hide = () => (tip.style.opacity = 0);
  for (const sel of [markers, lanePaths.select(".lane-hit")]) {
    sel.on("pointerenter", show).on("pointermove", move).on("pointerleave", hide);
  }
}
